# DNA Steering / Coordination 交接包（2026-11-02）

## 0. 这是什么

这是 `MaleCNS/malecns_fusion_nav` 中 **dna_steering 最新主线** 的迁移交接包，不是完整 10.7 GB 仓库拷贝。当前主线是：

> 六足 S/P 神经运动原语 + 五种子复现与机制归因（`coordination-replication-v1`）。

来源主机工作目录：

```text
C:\Users\86138\Desktop\MaleCNS\malecns_fusion_nav\malecns_fusion_nav
```

来源批次：

```text
research/dna_steering/results/coordination_replication_20261102_01
```

本包包含源码、协议与修订、冻结模型权重、汇总表/图、开发世界参数和关键历史摘要；**排除了约 0.9 GB 的逐回合 NPZ 轨迹**（见 `ARTIFACTS_EXCLUDED.md`）。排除的数据不影响在另一台主机上阅读结论、加载模型或继续新实验；若需要重新做完整逐回合分析，应从来源主机复制完整批次或使用 `frozen_source` 在新批次目录重跑（重跑不是新独立数据）。

最新批次测试已经打开。**不要在本批上继续调参、挑种子、换容差或增加方法。** 新研究必须新建批次、新种子和新协议。

## 1. 最新主线结论（先读这一段）

五种子复现批次实际执行：

- 10 个方法，5 个独立初始化/采样种子 `501–505`，50 个拟合；
- 每拟合 720 次更新，共 36,000 个逐拟合更新（7,200 次种子批量 Adam 调用）；
- 90 个训练世界、90 个开发世界，每拟合每次 15 回合，共 540,000 训练回合（重复同 90 个基础世界，不是 540,000 个独立环境）；
- 主测试：552 个配对场景、108 个基础物理情境、27,600 个完整回合；
- 另 8 个世界 1,600 次查询 / 800 个诊断闭环，急性干预 1,080 回合；
- 当前 `completion.json`：`test_closed_loop_episodes=29480`。

主终点是最后 1.5 s 的方向 MAE ≤ 0.15 rad 且速度 MAE ≤ 0.03 m/s。统一慢伺服 `tau=.085 s`、目标 `.18 m/s` 下的五种子平均通过率：

| 方法 | 通过率 | 种子范围 |
|---|---:|---:|
| 完整 roles | 61.3% | 11.7–100% |
| 同参数 generic | 28.0% | 0–100% |
| 去历史 roles_ff | 0.0% | 0–0% |
| 等参数功能前馈 functional_ff | 22.7% | 0–73.3% |
| 完整状态功能前馈 functional_state | 15.3% | 0–70.0% |
| 去局部反馈 no_local | 24.7% | 0–55.0% |
| 普通有状态 C/A | 48.7% | 0–100% |
| 集中有状态 C/A | 0.0% | 0–0% |

匹配旧每腿执行器分布（`tau=.065–.09 s`）时：roles 平均 89.7%、最差 80%；generic 64.7%；普通有状态 C/A 85.0%、最差 63.3%。平均差距很小。

五项预定主比较均使用 99% 区间（种子 × 基础世界配对重采样）；正值表示左侧通过率更高：

| 比较 | 增量（百分点） | 99% 区间 |
|---|---:|---|
| roles − generic，统一慢 | +33.3 | [−38.0, +99.3] |
| roles − functional_ff，统一慢 | +38.7 | [−13.3, +99.3] |
| roles − functional_state，统一慢 | +46.0 | [+15.0, +84.3] |
| functional_state − generic_state，统一慢 | +15.3 | [0.0, +53.7] |
| roles − generic，匹配旧执行器分布 | +25.0 | [−15.3, +77.0] |

**核心判断：**

- 上一阶段的 100% 通过率没有跨种子、跨执行器条件稳定复现；roles 的坐标增量主比较区间含零，不能宣称“特定果蝇招募结构具有可重复独立优势”。
- 控制历史/递归在高需求、慢执行器条件下有价值；但普通有状态 C/A 接近完整网络，人工完整状态前馈也能达到部分效果。支持的是“一般动态记忆/反馈的条件性价值”，不是特定生物连接不可替代。
- 持续接触故障期间 roles 23.75% vs 重训去局部反馈 22.92%，接触特异补偿未确认。
- 功能坐标在完整状态前馈的**开发学习效率**上有探索性正信号（五种子平均约 168 vs 324 更新达到 95% 开发容差）；这是次要分析，不能替代主泛化结果。
- 容差敏感：`.03 m/s` 的排名在 `.02` 可反转；不要只取单一阈值作为普遍优势。
- 本批没有四足动力学、三维平衡、完整 MPC 或实机实验。只支持“有上限的四足仿真原则验证”，不支持直接迁移现有权重或投入实机。

更完整的科研判断见：

```text
research/dna_steering/results/coordination_replication_20261102_01/confirmation/interpretation.md
research/dna_steering/results/coordination_replication_20261102_01/confirmation/result.md
research/dna_steering/quadruped_transfer.md
```

## 2. 包内布局

```text
dna_steering_handoff_20261102/
  HANDOFF.md                  # 本文件
  README.md                   # 当前 dna_steering 总入口（含历史索引）
  PACKAGE_INFO.json
  MANIFEST.csv
  CHECKSUMS.sha256
  requirements.txt
  ARTIFACTS_EXCLUDED.md
  environment/
    runtime_environment.json
    bootstrap_windows.ps1
    bootstrap_linux.sh
  tools/
    verify_handoff.py
  docs/
    modules/                  # coordination/replication/recruitment/phase 实现与原理
    reports/                  # 原始研究报告与历史摘要
  research/dna_steering/
    *.py, *.md, requirements.txt, __init__.py
    biology/                  # 身份映射代码/清单（不含大型注释与 eLife 原始数据）
    results/
      coordination_replication_20261102_01/   # 最新主线：非 NPZ 全量
      coordination_stage1_20261102_01/         # 前一阶段摘要/权重（非 NPZ）
      phase03_20261031_01/                     # 历史摘要
      structure_physiology_20261031_01/        # 历史摘要
      primitive_v22_20261101_01/               # 历史摘要
      phase02_20261031_07/                     # 历史摘要
```

`research/dna_steering/results/coordination_replication_20261102_01` 包含：

- `protocol.json`、`protocol_amendment*.json`、`completion.json`、`frozen.json`、`runtime_environment.json`、`training_status.json`；
- `source/`、`training_source/`、`baseline_source/`、`paired_baseline_source/`、`frozen_source/`；
- `models/`：10 方法 × 5 种子的 initial/selected/last/240/480/720 权重及 `resume.pt`；
- `train_worlds.pt`、`dev_worlds.pt`、`reachability/`；
- `confirmation/`：`result.md`、`interpretation.md`、`metrics.csv`、`summary.csv`、`by_*.csv`、主比较 CSV、PNG、世界参数；
- `acute_interventions/` 与 `demand_diagnostic/` 的 CSV/JSON/世界参数。

**重要：** `protocol.json` 是初始八方法/两比较版本；最终十方法/五比较以 `protocol_amendment*.json`、`frozen.json` 和 `completion.json` 为准。不要只读 `protocol.json` 就当作最终协议。

## 3. 环境与快速开始

来源环境：Windows，Python 3.12.3，CPU，torch 2.15.0，numpy 2.4.6；训练时每个训练任务 1 thread。没有 GPU 依赖。Linux 也可运行，命令把 `py -3.12` 换成 `python3.12`。

在包根目录（包含 `research/` 的目录）执行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest research.dna_steering.test_replication research.dna_steering.test_coordination -v
python tools/verify_handoff.py
```

Linux/macOS：

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest research.dna_steering.test_replication research.dna_steering.test_coordination -v
python tools/verify_handoff.py
```

若 pip 在目标主机上拉到不合适的 PyTorch 轮子，可使用 CPU 索引安装：

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

加载一个冻结模型（调用者提供 `N` 和当前观测）：

```python
from pathlib import Path
import torch
from research.dna_steering.replication_core import SeedPolicy

root = Path("research/dna_steering/results/coordination_replication_20261102_01")
model = SeedPolicy("roles", [501])
model.load_state_dict(torch.load(root / "models/roles/501/selected.pt", weights_only=True))
model.reset(N)
with torch.no_grad():
    foot_targets = model((global_observation, local_observation))  # (N,7), (N,6,5) -> (N,6) m
```

回合开始时 `reset(N)`，回合内保留模型状态。单拟合权重仍带长度 1 的种子轴。其他方法替换 `"roles"` 和路径；方法名：`roles`、`generic`、`roles_ff`、`functional_ff`、`generic_ff`、`no_local`、`ca`、`central`、`functional_state`、`generic_state`。

## 4. 不要做什么

- **不要**在已打开的 `coordination_replication_20261102_01` 上继续调参、重选模型、换容差、增加神经元/方法来寻找阳性结果。
- **不要**把 `confirm`/`train` 在旧批次目录中重跑当作新独立证据；固定种子重跑只能算复现。
- **不要**把旧已打开的 `245301` 等世界改目录后当作新独立数据；新实验必须生成新种子/新世界/新协议。
- **不要**把平面六足结果外推为四足稳定行走、三维平衡、实机安全或完整 MPC。
- **不要**把生理来源先验当作已被证明的神经结构不可替代；本批没有唯一 Bio 优势结论。
- **不要**只读 `protocol.json`；必须读取 amendments、`frozen.json`、`completion.json`。

## 5. 后续优先级

1. **先理解敏感性，不急着加自由度。** 使用现有 50 个拟合与已存表，分析种子、执行器工作点、容差和高需求尾部；避免用新测试寻找有利配方。
2. **若进入四足：** 只做一个固定预算、三维四足仿真原则验证。完整原语、人工有状态 C/A、完整状态功能/去符号前馈使用同一低层稳定器、同一观测和动作域，至少五种子；核心是学习效率、执行器变化和故障期间表现。低层不能代替高层完成航向任务。不要直接迁移权重或上实机。
3. **若回到转向/Phase 3：** 读取 `phase3.md`、`structure_physiology.md` 和对应 `results/.../confirmation/result.md`。历史结论指出完整 Bio 未稳定优于公平整定 PID/人工基线；GRU 训练稳定性问题仍保留。
4. **新实验契约：** 新批次目录、新训练/开发/测试种子、开测前协议与修订、冻结源码、完整失败保留。报告必须区分“开发学习效率”“独立测试泛化”“机制解释”。

## 6. 复现性与来源

- 工作目录没有 Git 元数据；版本使用显式目录名、协议 JSON、源码快照和本包 `MANIFEST.csv`/`CHECKSUMS.sha256` 记录。
- 本包由来源主机在 2026-11-02 生成；所有复制文件的 SHA256 在 `CHECKSUMS.sha256`，逐文件大小在 `MANIFEST.csv`。
- 校验：

```powershell
Get-FileHash -Algorithm SHA256 (Get-ChildItem -Recurse -File | Where-Object {$_.Name -ne 'CHECKSUMS.sha256'})
```

或 Linux：

```bash
sha256sum -c CHECKSUMS.sha256
```

- 完整逐回合 NPZ 与历史批次大结果保留在来源目录；见 `ARTIFACTS_EXCLUDED.md`。若需要完整审计，请从来源主机复制，不要用汇总表反推逐回合数据。

## 7. 来源与历史索引

当前主线前序：

- 协调第一阶段：`research/dna_steering/results/coordination_stage1_20261102_01/confirmation/result.md`；
- 五种子复现：`research/dna_steering/results/coordination_replication_20261102_01/confirmation/result.md`；
- 原始研究报告：`docs/reports/MaleCNS_DNa01_DNa02_双时间尺度转向控制_研究与Codex实施报告_20261030.md`；
- 机制与边界：`docs/modules/replication_implementation.md`、`docs/modules/replication_principles.md`；
- 四足判断：`research/dna_steering/quadruped_transfer.md`；
- 历史 Phase 0–3：`research/dna_steering/README.md` 顶部索引与 `research/dna_steering/phase3.md`。
