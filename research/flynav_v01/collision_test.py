"""One frozen physical collision benchmark; shared images, independent labels."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from research.flynav_v01.collision_scenes import make_scenes, render_scene
from research.flynav_v01.data import load_lc4
from research.flynav_v01.network import lc4_readout
from research.flynav_v01.pipeline import VideoDualPath

ROOT = Path(__file__).resolve().parents[2]
MODULE = Path(__file__).resolve().parent
MODELS = ['BIO+LPLC2', 'SMOOTH+LPLC2', 'MOMENT+LPLC2', 'CONSTANT+LPLC2',
          'LC4-only', 'LPLC2-only', 'DIRECT-flow', 'MASK-only']


def finite_mean(values, axis=0):
    values = np.asarray(values)
    valid = np.isfinite(values)
    count = valid.sum(axis=axis)
    return np.divide(np.where(valid, values, 0).sum(axis=axis), count,
                     out=np.full(np.shape(count), np.nan), where=count > 0)


def direct_features(encoded):
    """Twelve pre-network features from the identical estimated flow/expansion."""
    flow, expansion = encoded['flow'], encoded['expansion']
    h, w = expansion.shape
    values, complete = [], []
    for rows in (slice(0, h // 2), slice(h // 2, h)):
        for cols in (slice(0, w // 2), slice(w // 2, w)):
            for channel in (flow[rows, cols, 0], flow[rows, cols, 1], expansion[rows, cols]):
                values.append(float(finite_mean(channel.reshape(-1))))
                complete.append(bool(np.isfinite(channel).all()))
    return np.array(values), np.array(complete)


def summarize(values, complete):
    """Fixed causal temporal summary; no forward fill or test-fitted imputation."""
    values, complete = np.asarray(values), np.asarray(complete)
    valid = np.isfinite(values)
    x = np.concatenate([values[-1], finite_mean(values), valid.mean(axis=0),
                        complete.mean(axis=0), valid[-1].astype(float)])
    return x, bool(valid.any())


def extract_scene(scene, config, pipe):
    pipe.reset()
    history = {m: [] for m in MODELS if m != 'MASK-only'}
    support = {m: [] for m in history}
    coverage, first, last = [], None, None
    render_s = encode_s = 0.
    frames = iter(render_scene(scene, config, pipe.encoder.shape))
    for _ in range(config['frames']):
        start = perf_counter()
        frame = next(frames)
        render_s += perf_counter() - start
        if first is None:
            first = frame
        last = frame
        start = perf_counter()
        out = pipe.step(frame, 1 / config['fps'])
        if not out['ready']:
            encode_s += perf_counter() - start
            continue
        coverage.append(float(out['encoder']['flow_valid'].mean()))
        base, comp = out['features'], out['complete_support']
        for variant in ['BIO', 'SMOOTH', 'MOMENT', 'CONSTANT']:
            if variant == 'BIO':
                feat = base.copy()
            else:
                bilateral = []
                for side in ('L', 'R'):
                    projection = out['projection'][side]
                    columns = np.where(projection['valid'], projection['values'], 0.)
                    bilateral.extend(lc4_readout(pipe.data[side], columns, variant)['features'])
                feat = np.concatenate([bilateral, base[4:]])
                feat[~out['valid']] = np.nan
            name = variant + '+LPLC2'
            history[name].append(feat)
            support[name].append(comp)
        for name, selected in [('LC4-only', slice(0, 4)), ('LPLC2-only', slice(4, None))]:
            history[name].append(base[selected])
            support[name].append(comp[selected])
        feat, comp_direct = direct_features(out['encoder'])
        history['DIRECT-flow'].append(feat)
        support['DIRECT-flow'].append(comp_direct)
        encode_s += perf_counter() - start
    features, available = {}, {}
    for name in history:
        features[name], available[name] = summarize(history[name], support[name])
    # Isolate any predictability supplied by missingness, without motion values.
    features['MASK-only'] = features['BIO+LPLC2'][26:].copy()
    available['MASK-only'] = available['BIO+LPLC2']
    return features, available, dict(flow_coverage=float(np.mean(coverage)), render_s=render_s,
                                     shared_extraction_s=encode_s), (first, last)


def fit_head(x, y, l2):
    """Train-only preprocessing and one deterministic regularized logistic fit."""
    median = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.
                       for col in x.T])
    filled = np.where(np.isfinite(x), x, median)
    mean, scale = filled.mean(axis=0), filled.std(axis=0)
    scale[scale < 1e-12] = 1.
    z = (filled - mean) / scale
    design = np.column_stack([z, np.ones(len(z))])

    def objective(beta):
        logits = design @ beta
        loss = np.mean(np.logaddexp(0, logits) - y * logits) + l2 / 2 * (beta[:-1] @ beta[:-1])
        gradient = design.T @ (expit(logits) - y) / len(y)
        gradient[:-1] += l2 * beta[:-1]
        return loss, gradient

    fitted = minimize(objective, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter': 500, 'gtol': 1e-8, 'ftol': 1e-12})
    if not fitted.success:
        raise RuntimeError(f'Head did not converge: {fitted.message}')
    return dict(median=median, mean=mean, scale=scale, beta=fitted.x,
                input_rank=int(np.linalg.matrix_rank(z)), iterations=int(fitted.nit))


def predict(head, x):
    filled = np.where(np.isfinite(x), x, head['median'])
    return expit((filled - head['mean']) / head['scale'] @ head['beta'][:-1] + head['beta'][-1])


def average_precision(y, score):
    """Stepwise PR area with tied scores handled at shared thresholds."""
    y, score = np.asarray(y), np.asarray(score)
    if y.sum() == 0:
        return None
    order = np.argsort(-score, kind='stable')
    labels, sorted_score = y[order], score[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_score) != 0), len(y) - 1]
    tp = np.cumsum(labels)[ends]
    return float(np.sum(np.diff(np.r_[0, tp]) / y.sum() * tp / (ends + 1)))


def choose_threshold(y, score, available, limit):
    choices = np.r_[np.inf, np.unique(score)[::-1]]
    best, threshold = (-1., -1., -np.inf), float('inf')
    for value in choices:
        alarm = available & (score >= value)
        recall, fpr = alarm[y == 1].mean(), alarm[y == 0].mean()
        key = (float(recall), -float(fpr), float(value))
        if fpr <= limit and key > best:
            best, threshold = key, float(value)
    return threshold


def metrics(y, score, available, threshold):
    positive, negative = y == 1, y == 0
    auc = ((rankdata(score)[positive].sum() - positive.sum() * (positive.sum() + 1) / 2)
           / (positive.sum() * negative.sum())) if positive.any() and negative.any() else None
    alarm = available & (score >= threshold)
    return dict(ap=average_precision(y, score), auroc=float(auc) if auc is not None else None,
                brier=float(np.mean((score - y) ** 2)), coverage=float(available.mean()),
                available_ap=average_precision(y[available], score[available]) if available.any() else None,
                recall=float(alarm[positive].mean()), fpr=float(alarm[negative].mean()),
                positive_abstentions=int((~available & positive).sum()), samples=len(y))


def save_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output):
    config = json.loads((MODULE / 'collision_config.json').read_text(encoding='utf-8'))
    video = json.loads((ROOT / config['video_config']).read_text(encoding='utf-8'))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    code_dir = output / 'code'
    code_dir.mkdir()
    for source in MODULE.glob('*.py'):
        shutil.copy2(source, code_dir / source.name)
    for name in ['collision_config.json', 'collision_protocol.md', 'video_config.json']:
        shutil.copy2(MODULE / name, output / name)
    sources = list((ROOT / video['source_root'] / 'frozen_A').glob('prepared_*.npz'))
    sources += list((ROOT / video['source_root']).glob('model_weights_*.npz'))
    sources += list((ROOT / video['source_root']).parent.glob('independent_grid_*.csv'))
    manifest = dict(started=datetime.now().isoformat(), python=sys.version,
                    numpy=np.__version__, scipy=scipy.__version__,
                    sources=[dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size,
                                  modified=datetime.fromtimestamp(p.stat().st_mtime).isoformat()) for p in sources])
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    scenes = make_scenes(config)
    (output / 'scenes.json').write_text(json.dumps(scenes, indent=2), encoding='utf-8')
    data = load_lc4(ROOT / video['source_root'])
    pipe = VideoDualPath(data, video)
    xs, av = {m: [] for m in MODELS}, {m: [] for m in MODELS}
    timings, examples = [], {}
    for index, scene in enumerate(scenes):
        feature, available, timing, images = extract_scene(scene, config, pipe)
        for name in MODELS:
            xs[name].append(feature[name])
            av[name].append(available[name])
        timings.append(dict(id=scene['id'], **timing))
        if scene['split'] == 'test':
            examples.setdefault((scene['condition'], scene['label']), images[-1])
        if (index + 1) % 32 == 0:
            print(f'Extracted {index + 1}/{len(scenes)} videos', flush=True)
    xs, av = {m: np.asarray(v) for m, v in xs.items()}, {m: np.asarray(v) for m, v in av.items()}
    labels = np.array([s['label'] for s in scenes])
    groups = np.array([s['group'] for s in scenes])
    splits = np.array([s['split'] for s in scenes])
    conditions = np.array([s['condition'] for s in scenes])
    np.savez_compressed(output / 'features.npz', **xs, **{m + '_available': a for m, a in av.items()},
                        labels=labels, groups=groups, splits=splits, conditions=conditions)
    save_csv(output / 'timing.csv', timings)
    train, validation, test = (splits == name for name in ['train', 'validation', 'test'])
    rows, prediction_rows, complexity, test_scores, heads = [], [], [], {}, {}
    prior = float(labels[train].mean())
    for name in MODELS:
        start = perf_counter()
        head = fit_head(xs[name][train], labels[train], config['logistic_l2'])
        fit_s = perf_counter() - start
        start = perf_counter()
        scores = predict(head, xs[name])
        predict_s = perf_counter() - start
        scores[~av[name]] = prior
        threshold = choose_threshold(labels[validation], scores[validation], av[name][validation],
                                     config['validation_fpr_limit'])
        test_scores[name] = scores[test]
        for condition in ['ALL'] + config['conditions']:
            selected = test & ((conditions == condition) if condition != 'ALL' else True)
            rows.append(dict(model=name, condition=condition,
                             **metrics(labels[selected], scores[selected], av[name][selected], threshold)))
        for i in np.flatnonzero(test):
            prediction_rows.append(dict(id=scenes[i]['id'], group=int(groups[i]), condition=conditions[i],
                                        label=int(labels[i]), model=name, probability=float(scores[i]),
                                        available=bool(av[name][i]), alarm=bool(av[name][i] and scores[i] >= threshold)))
        complexity.append(dict(model=name, head_parameters=len(head['beta']), input_rank=head['input_rank'],
                               fit_seconds=fit_s, prediction_seconds_all_videos=predict_s,
                               iterations=head['iterations'],
                               threshold=threshold if np.isfinite(threshold) else 'no_alarm'))
        heads[name] = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in head.items()}
        heads[name]['threshold'] = threshold if np.isfinite(threshold) else None
    (output / 'heads.json').write_text(json.dumps(heads, indent=2), encoding='utf-8')
    save_csv(output / 'metrics.csv', rows)
    save_csv(output / 'predictions.csv', prediction_rows)
    save_csv(output / 'complexity.csv', complexity)
    rng = np.random.default_rng(config['seed'] + 1)
    test_groups = np.unique(groups[test])
    indices = [np.flatnonzero(groups[test] == group) for group in test_groups]
    draws = [np.concatenate([indices[i] for i in rng.integers(len(indices), size=len(indices))])
             for _ in range(config['bootstrap_replicates'])]
    comparisons = []
    y = labels[test]
    for other in ['MOMENT+LPLC2', 'SMOOTH+LPLC2', 'DIRECT-flow']:
        differences = [average_precision(y[idx], test_scores['BIO+LPLC2'][idx])
                       - average_precision(y[idx], test_scores[other][idx]) for idx in draws]
        lower, upper = np.quantile(differences, [.025, .975])
        comparisons.append(dict(comparison='BIO+LPLC2 minus ' + other,
                                ap_difference=average_precision(y, test_scores['BIO+LPLC2']) - average_precision(y, test_scores[other]),
                                descriptive_lower=float(lower), descriptive_upper=float(upper)))
    save_csv(output / 'comparisons.csv', comparisons)
    fig, axes = plt.subplots(8, 2, figsize=(5, 15))
    for row, condition in enumerate(config['conditions']):
        for col in range(2):
            axes[row, col].imshow(examples[(condition, col)], cmap='gray', vmin=0, vmax=1)
            axes[row, col].set_title(condition + (' / contact' if col else ' / near miss'), fontsize=8)
            axes[row, col].axis('off')
    fig.tight_layout()
    fig.savefig(output / 'test_examples.png', dpi=140)
    plt.close(fig)
    report = ['# FlyNav 动态碰撞测试：首轮结果', '',
              '这是 320 条物理仿真视频的有限测试；训练/验证/测试为 128/64/128 条，按 160 个独立场景组隔离。',
              '图像驱动模型，连续时间接触几何独立产生标签。类别比例 50%；不代表实测机器人或真实 LPLC2 机制验证。', '',
              '| 模型 | AP | AUROC | 覆盖率 | 召回 | 测试FPR | 头参数 |', '|---|---:|---:|---:|---:|---:|---:|']
    for row, cost in zip([r for r in rows if r['condition'] == 'ALL'], complexity):
        report.append(f"| {row['model']} | {row['ap']:.4f} | {row['auroc']:.4f} | {row['coverage']:.3f} | {row['recall']:.3f} | {row['fpr']:.3f} | {cost['head_parameters']} |")
    report += ['', '阈值在验证集按 FPR≤0.10 选择；测试 FPR 不保证≤0.10。弃权不报警，真实威胁弃权计入系统漏报。',
               '所有样本 AP 使用训练类别比例作为全缺失回退；可用子集 AP、阳性弃权数和分条件指标另见 metrics.csv。', '',
               '## 预定配对比较', '', '| 比较 | AP差 | 描述性95%区间 |', '|---|---:|---|']
    for row in comparisons:
        report.append(f"| {row['comparison']} | {row['ap_difference']:+.4f} | [{row['descriptive_lower']:+.4f}, {row['descriptive_upper']:+.4f}] |")
    report += ['', '以64个测试场景组为单位，500次配对bootstrap；区间未经多重性调整，仅作探索性描述。', '',
               '## 复杂度与计算范围', '',
               f"现有 K 共 {sum(d.kernel.size for d in data.values())} 个固定矩阵元素；BIO W 共 {sum(d.bio.size for d in data.values())} 个元素。",
               f"LC4链可精确折叠为 {sum(d.kernel.shape[1] * 2 for d in data.values())} 个有效滤波系数。未重复训练等价模型。",
               f"全部视频渲染累计 {sum(t['render_s'] for t in timings):.2f} s；共享编码与所有特征提取累计 {sum(t['shared_extraction_s'] for t in timings):.2f} s。",
               '这里复用了共同计算；不是各模型独立端到端延迟基准。固定系数、训练参数、输入秩、计算量不能互相替代。', '',
               '## 限制', '',
               '球体恒速、同高度、短观察窗及有限参数范围；相机90°为工程约定，q条带仍未生物标定。',
               '模型保留原有小位移LK、整侧缺失规则和工程LPLC2，未因成绩调整。缺失标记进入任务头，MASK-only用于检验这类捷径。',
               '本轮只有预定时刻的风险判断，没有首次预警提前量、真实局部抑制机制或机器人闭环结论。', '',
               '![测试末帧示例](test_examples.png)', '',
               '完整逐视频预测、场景参数、特征、拟合参数、来源记录与实际源码均保存在本目录。']
    (output / 'report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(json.dumps(dict(output=str(output), videos=len(scenes), test_videos=int(test.sum()),
                          metrics=[r for r in rows if r['condition'] == 'ALL']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    run(parser.parse_args().out)
