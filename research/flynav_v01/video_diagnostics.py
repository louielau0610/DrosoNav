"""Finite shared-video diagnostics. Analytic motion is evaluation-only."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.ndimage import gaussian_filter, map_coordinates

from research.flynav_v01.data import load_lc4
from research.flynav_v01.pipeline import VideoDualPath

ROOT = Path(__file__).resolve().parents[2]
MODULE = Path(__file__).resolve().parent


def image_cases(config):
    """Synthetic 2D texture warps, not robot scenes, distances or TTC labels."""
    settings = config['synthetic']
    h, w = config['image_shape']
    yy, xx = np.mgrid[:h, :w]
    position = np.stack([xx - (w - 1) / 2, yy - (h - 1) / 2], axis=-1)
    raw = gaussian_filter(np.random.default_rng(settings['seed']).normal(size=(h, w)), settings['texture_sigma'])
    low, high = settings['intensity_range']
    base = low + (high - low) * (raw - raw.min()) / np.ptp(raw)
    angle = settings['rotation_radians']
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    conditions = [('static', np.eye(2), [0, 0]),
                  ('translation', np.eye(2), settings['translation_pixels']),
                  ('expansion', np.eye(2) * settings['scale'], [0, 0]),
                  ('contraction', np.eye(2) / settings['scale'], [0, 0]),
                  ('rotation', rotation, [0, 0]), ('darkening', np.eye(2), [0, 0]),
                  ('textureless', np.eye(2), [0, 0]),
                  ('translation_half_missing', np.eye(2), settings['translation_pixels'])]
    for name, matrix, offset in conditions:
        frames = []
        mask = xx >= w / 2 if name == 'translation_half_missing' else np.ones((h, w), dtype=bool)
        for index in range(settings['frames_per_case']):
            original = (position - index * np.asarray(offset)) @ np.linalg.matrix_power(matrix, -index).T
            frame = map_coordinates(base, [original[..., 1] + (h - 1) / 2,
                                           original[..., 0] + (w - 1) / 2], order=3, mode='reflect')
            if name == 'darkening':
                frame = frame - index * settings['darkening']
            if name == 'textureless':
                frame = np.full((h, w), .5)
            frames.append(np.clip(frame, 0, 1))
        expected_flow = (position @ matrix.T + np.asarray(offset) - position) / config['dt_seconds']
        yield name, np.stack(frames), mask, expected_flow


def finite_mean(values):
    finite = np.asarray(values)[np.isfinite(values)]
    return float(finite.mean()) if finite.size else None


def plot_saved(output, filename='video_diagnostics.png'):
    """Render saved arrays only; no repeated image encoding or network execution."""
    output = Path(output)
    with (output / 'sequence_metrics.csv').open(encoding='utf-8', newline='') as f:
        names = list(dict.fromkeys(row['case'] for row in csv.DictReader(f)))
    cmap = plt.get_cmap('magma').with_extremes(bad='#9babb8')
    fig, axes = plt.subplots(4, 4, figsize=(14, 14), constrained_layout=True)
    with np.load(output / 'diagnostic_arrays.npz', allow_pickle=False) as saved:
        for index, name in enumerate(names):
            frame = saved[f'{name}_frames'][-1]
            flow = saved[f'{name}_last_flow']
            mask = saved[f'{name}_pixel_mask']
            row, col = index // 2, (index % 2) * 2
            ax = axes[row, col]
            ax.imshow(frame, cmap='gray', vmin=0, vmax=1)
            yy, xx = np.mgrid[:frame.shape[0], :frame.shape[1]]
            stride = (slice(None, None, 8), slice(None, None, 8))
            ax.quiver(xx[stride], yy[stride], flow[..., 0][stride], flow[..., 1][stride],
                      color='#ef9645', angles='xy', scale_units='xy', scale=1.5)
            if not mask.all():
                ax.contour(mask.astype(float), levels=[.5], colors='#69c8f2', linewidths=.8)
            ax.set_title(f'{name}\nvalid flow={saved[f"{name}_last_flow_valid"].mean():.2f}')
            ax.axis('off')
            ax = axes[row, col + 1]
            im = ax.imshow(saved[f'{name}_last_expansion'], cmap=cmap, vmin=0, vmax=.35)
            ax.set_title('Estimated positive expansion (1/s)\ngray = unavailable; display clipped at 0.35')
            ax.axis('off')
    fig.colorbar(im, ax=axes[:, 1::2], shrink=.55, label='positive expansion (1/s)')
    fig.suptitle('Shared image input diagnostics - synthetic textures, no physical collision labels', fontsize=14)
    fig.savefig(output / filename, dpi=140)
    plt.close(fig)


def run(output):
    config = json.loads((MODULE / 'video_config.json').read_text(encoding='utf-8'))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'code').mkdir()
    for name in ('__init__.py', 'data.py', 'network.py', 'vision.py', 'projection.py',
                 'pipeline.py', 'video_diagnostics.py', 'test_video.py'):
        shutil.copyfile(MODULE / name, output / 'code' / name)
    shutil.copyfile(MODULE / 'video_config.json', output / 'config.json')
    source = ROOT / config['source_root']
    paths = [source / 'frozen_A' / f'prepared_{s}.npz' for s in ('L', 'R')]
    paths += [source / f'model_weights_{s}.npz' for s in ('L', 'R')]
    paths += [source.parent / f'independent_grid_{s}.csv' for s in ('L', 'R')]
    manifest = dict(version=config['version'], timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                    input_kind='synthetic grayscale image sequences and known sensor masks',
                    evaluation_only='analytic flow is never passed to VideoDualPath', camera_calibrated=False,
                    collision_benchmark=False, training=False, dataset='male-cns:v1.0',
                    python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                    matplotlib=matplotlib.__version__,
                    sources=[dict(path=p.relative_to(ROOT).as_posix(), bytes=p.stat().st_size,
                                  modified=datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat()) for p in paths])
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    data = load_lc4(source)
    pipe = VideoDualPath(data, config)
    rows, features, saved = [], [], {}
    for case_index, (name, frames, mask, expected_flow) in enumerate(image_cases(config)):
        pipe.reset()
        saved[f'{name}_frames'] = frames
        saved[f'{name}_pixel_mask'] = mask
        saved[f'{name}_evaluation_flow'] = expected_flow
        for frame_index, frame in enumerate(frames):
            result = pipe.step(frame, config['dt_seconds'], mask)
            if not result['ready']:
                continue
            encoded = result['encoder']
            valid = encoded['flow_valid']
            error = np.linalg.norm(encoded['flow'] - expected_flow, axis=-1)
            rows.append(dict(case=name, frame=frame_index, valid_flow_fraction=float(valid.mean()),
                             flow_endpoint_error_px_s=finite_mean(error),
                             expansion_mean_per_s=finite_mean(encoded['expansion']),
                             lc4_mean_per_s=finite_mean(result['features'][:4]),
                             lplc2_mean_px_s=finite_mean(result['features'][4:]),
                             valid_feature_count=int(result['valid'].sum()),
                             complete_feature_count=int(result['complete_support'].sum())))
            for label, value, valid_feature, complete in zip(result['feature_names'], result['features'],
                                                             result['valid'], result['complete_support']):
                features.append(dict(case=name, frame=frame_index, feature=label,
                                     value=float(value) if np.isfinite(value) else None,
                                     valid=bool(valid_feature), complete_support=bool(complete)))
        saved[f'{name}_last_flow'] = encoded['flow']
        saved[f'{name}_last_flow_valid'] = encoded['flow_valid']
        saved[f'{name}_last_expansion'] = encoded['expansion']
        saved[f'{name}_last_features'] = result['features']
    np.savez_compressed(output / 'diagnostic_arrays.npz', **saved)
    for filename, records in [('sequence_metrics.csv', rows), ('features.csv', features)]:
        with (output / filename).open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    plot_saved(output)
    report = '''# 共同图像输入与工程柱投影：有限诊断

本轮使用8种合成二维纹理序列，每种4帧、3次因果帧对估计。网络只接收图像、dt和已知传感器缺失掩码；解析运动仅进入误差评估。它不是几何碰撞任务，也没有风险头或动作输出。配置及源码在运行前保存。

| 条件（末帧对） | 有效流比例 | 光流端点误差 px/s | LC4均值 1/s | LPLC2均值 px/s | 有效/完整特征 |
|---|---:|---:|---:|---:|---:|
'''
    def display(value):
        return 'NA' if value is None else f'{value:.5f}'
    for r in rows:
        if r['frame'] == config['synthetic']['frames_per_case'] - 1:
            report += f"| {r['case']} | {r['valid_flow_fraction']:.3f} | {display(r['flow_endpoint_error_px_s'])} | {display(r['lc4_mean_per_s'])} | {display(r['lplc2_mean_px_s'])} | {r['valid_feature_count']}/{r['complete_feature_count']} |\n"
    report += '''
LC4与LPLC2的单位、池化方式和空间维度不同，不比较两列数值大小来判断通路优劣。光流端点误差只对被接受像素统计，必须结合有效比例解释；NA不是零误差。complete表示支持完整，不是预测正确或风险可靠。

![共同视频诊断](video_diagnostics.png)

投影为明确的engineering_surrogate：q不变，左/右q递增分别向图像左/右外侧，垂直方向均值池化。它舍弃垂直结构且没有相机内参或视角标定。光流有效像素形成动态支持；投影在可见支持上重新归一化，空柱保留未知。任一必需柱完全未知时，该侧LC4读出保守标为未知；生物观看向量缺失仍独立保存。

本实现只支持小帧间位移。强亮度变化与低纹理可导致证据不可用；质量掩码并不保证识别所有遮挡或大位移。平移/旋转光流估计误差及正值整流可能产生正扩张偏差，不能把小正响应解释成真实逼近。上一轮半侧可见平移失败记录仍保留。

完成内容：共享图像编码、单位明确的光流、局部扩张代理、双侧q工程投影、同一流驱动的径向bank及有效性传递。尚未完成：真实视网膜映射、独立碰撞标签、任务头训练、真实连接优势或机器人行为验证。下一步先冻结独立物理任务协议，并将当前测得的接口限制写入适用范围。
'''
    (output / 'report.md').write_text(report, encoding='utf-8')
    print(json.dumps(dict(output=str(output), frame_pairs=len(rows), feature_records=len(features),
                          collision_benchmark=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    run(parser.parse_args().output)
