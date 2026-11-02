"""Save a finite, synthetic feature diagnostic; never generate collision labels."""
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

from research.flynav_v01.data import load_lc4
from research.flynav_v01.network import DualPathNetwork, RadialOpponent


ROOT = Path(__file__).resolve().parents[2]
MODULE = Path(__file__).resolve().parent


def run(output):
    config_path = MODULE / 'diagnostic_config.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'code').mkdir()
    for name in ('__init__.py', 'data.py', 'network.py', 'test_core.py', 'diagnose.py'):
        shutil.copyfile(MODULE / name, output / 'code' / name)
    shutil.copyfile(config_path, output / 'config.json')
    source = ROOT / config['source_root']
    source_paths = [source / 'frozen_A' / f'prepared_{s}.npz' for s in ('L', 'R')]
    source_paths += [source / f'model_weights_{s}.npz' for s in ('L', 'R')]
    source_paths += [source.parent / f'independent_grid_{s}.csv' for s in ('L', 'R')]
    provenance = []
    for path in source_paths:
        stat = path.stat()
        provenance.append(dict(path=path.relative_to(ROOT).as_posix(), bytes=stat.st_size,
                               modified=datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()))
    manifest = dict(version=config['version'], dataset='male-cns:v1.0',
                    timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                    input_kind='synthetic optical flow and synthetic column activities',
                    scientific_benchmark=False, model_training=False, sources=provenance,
                    python=sys.version.split()[0], numpy=np.__version__, matplotlib=matplotlib.__version__)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')

    data = load_lc4(source)
    bank = RadialOpponent(config['image_shape'], config['centers_xy'], config['inner_radius_px'],
                          config['outer_radius_px'], config['inhibition_gain'])
    network = DualPathNetwork(data, bank)
    yy, xx = np.mgrid[:config['image_shape'][0], :config['image_shape'][1]]
    cx, cy = config['centers_xy'][0]
    displacement = np.stack([xx - cx, yy - cy], axis=-1)
    radius = np.linalg.norm(displacement, axis=-1, keepdims=True)
    radial = np.divide(displacement, radius, out=np.zeros_like(displacement), where=radius > 0)
    radial *= config['synthetic_flow_speed']
    rotation = np.stack([-radial[..., 1], radial[..., 0]], axis=-1)
    translation = np.broadcast_to([config['synthetic_flow_speed'], 0.], radial.shape).copy()
    all_valid = np.ones(xx.shape, dtype=bool)
    cases = [('expansion', radial, all_valid), ('contraction', -radial, all_valid),
             ('rotation', rotation, all_valid), ('translation', translation, all_valid),
             ('zero_flow', radial * 0, all_valid), ('translation_half_visible', translation, xx >= cx)]
    columns = {side: 1. + .5 * d.column_q for side, d in data.items()}
    rows, feature_rows = [], []
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for (name, flow, mask), ax in zip(cases, axes.flat):
        response = network.forward(columns, flow, mask)
        radial_result = response['lplc2']
        rows.append(dict(case=name, outward=float(radial_result['outward'][0]),
                         inward=float(radial_result['inward'][0]), opponent=float(radial_result['opponent'][0]),
                         support_fraction=float(radial_result['support_fraction'][0]),
                         complete_support=bool(radial_result['complete_support'][0])))
        for variant in config['variants']:
            for ablation in config['ablations']:
                result = network.forward(columns, flow, mask, variant, ablation)
                for label, value, valid, active in zip(result['feature_names'], result['features'],
                                                       result['valid'], result['active_mask']):
                    feature_rows.append(dict(case=name, variant=variant, ablation=ablation,
                                             feature=label, value=float(value), valid=bool(valid), active=bool(active)))
        stride = (slice(None, None, 3), slice(None, None, 3))
        ax.imshow(mask, vmin=0, vmax=1, cmap='Greys_r', alpha=.25)
        ax.quiver(xx[stride], yy[stride], flow[..., 0][stride], flow[..., 1][stride],
                  color='#2864a5', angles='xy', scale_units='xy', scale=.55)
        for r in (config['inner_radius_px'], config['outer_radius_px']):
            ax.add_patch(plt.Circle((cx, cy), r, fill=False, color='#a86a19', linewidth=1))
        ax.set_title(f"{name}\nscore={rows[-1]['opponent']:.3f}; support={rows[-1]['support_fraction']:.2f}")
        ax.set_aspect('equal')
        ax.set_xlabel('image x (pixels)')
        ax.set_ylabel('image y (pixels)')
    fig.suptitle('Synthetic flow diagnostics - no collision labels or robot evaluation', fontsize=13)
    fig.savefig(output / 'motion_diagnostics.png', dpi=150)
    plt.close(fig)
    for name, values in [('motion_responses.csv', rows), ('features.csv', feature_rows)]:
        with (output / name).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    half = rows[-1]
    report = f'''# 双通路核心：合成输入诊断

输入均为显式合成的单位速度运动场和 `1+0.5*q_column` 柱活动。柱信号不由运动场投影得到；这是两个输入端口的独立诊断，不是端到端视觉或碰撞性能实验。LC4的K及权重是真实冻结来源，LPLC2模板是工程参数。

固定一个中心、3–12像素环形窗口、抑制系数1；参数在计算前保存在config.json，没有拟合或优化。

| 合成运动 | 外向证据 | 内向证据 | 拮抗输出 | 视野内模板覆盖比例 |
|---|---:|---:|---:|---:|
'''
    for row in rows:
        report += f"| {row['case']} | {row['outward']:.6f} | {row['inward']:.6f} | {row['opponent']:.6f} | {row['support_fraction']:.4f} |\n"
    report += f'''
完整对称支持下，扩张响应为正，收缩、中心旋转、平移及零运动被抑制到数值零附近。半侧可见的平移产生{half['opponent']:.6f}的正输出，暴露简化拮抗对非对称可见区域的限制；不能将完整支持下的通过推广为一般运动选择性。

![合成运动与响应](motion_diagnostics.png)

features.csv保存四种LC4读出与三种分支消融的全部特征。MOMENT的输入幅度和空间中心单位不同；相同输出维数不证明相同有效容量。缺失viewing vector仍为左26、右38，不填补。配置、输入来源与代码副本均保留，历史文件不变。

后续工作：明确共享图像编码及相机投影；在独立物理任务中比较简单模型、双通路和结构对照。当前没有风险概率、动作输出、碰撞指标、训练或真实结构优势结论。
'''
    (output / 'report.md').write_text(report, encoding='utf-8')
    print(json.dumps(dict(output=str(output), cases=len(rows), feature_records=len(feature_rows),
                          partial_visibility_translation_score=half['opponent'], scientific_benchmark=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    run(parser.parse_args().output)
