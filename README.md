# DrosoNav · 912 参数果蝇启发动态足式导航回路

**DrosoNav**（PyTorch 核心类保留 `FlyNavCore` 以兼容全部已有权重）是本仓库唯一维护的导航主线。策略接收延迟到达的局部障碍物轨迹、自运动状态与目标方位，经由五个显式因子分解的可微模块（**912 个部署参数、6 个显式递归张量、81 个状态标量**），每拍以 **~1 ms 单核 CPU** 延迟直接输出前进速度与偏航角速度，挂接于冻结的 50 Hz 四足步态控制器之上。[回路实现](channel_competition/flynav_core.py) · [定稿权重](channel_competition/models/flynav_core/) · [锁定 blind300 证据](channel_competition/evidence/flynav_core/v2_2_blind300/)

---

## 核心实测成果（2026-11-30 统一进度）

所有学习策略在同等 PPO 训练预算下训练（200 轮课程、3,276,800 次环境转移、12,800 次更新、固定第 200 轮终点，5 个独立训练种子 `s101–s505`），并在**锁定未见 3D MuJoCo 盲测集 `blind300`**（3 个全新布局种子、150 个独立基础布局 × 2 镜像 × 5 种子 = **1,500 场/方法**）上一次性终审：

| 评测维度 | DrosoNav（912 参数） | 关键对照与统计检验 |
|---|---|---|
| **锁定盲测 `blind300`（1,500 场）** | **1,362/1,500（90.8% ± 1.0%）**，95% CI `[87.8%, 93.7%]`；跨 3,000 场 **0 撞墙、0 摔倒** | 领先全部 4 个同前端等预算神经基线 **`+13.4 至 +16.7 pp`**（`CfC+M2` 77.4%、`GRU+M2` 77.3%、`GRU+M2 large (30k)` 74.1%、`GRU+M2+MaxPool (32k)` 74.1%，锁定 7 项 Holm 全员 **`p = 0.0007`**） |
| **相对 905 参数基础电路（3 种子，900 场）** | 90.8% / 平均净空 **165.2 mm**（安全回合 **196.6 mm**） | 通过率 **`+7.8 pp`**（83.0% → 90.8%，`p = 1e-4`），**全回合平均净空翻倍**（81.7 → 165.2 mm，`p = 1.13e-18`；共通过配对 `+79.5 mm`），`dense_mixed` `+21.9 pp`、`cut_in` `+19.6 pp` |
| **等预算重训机制消融（`blind300`，5 种子）** | `No retreat/turn` 87.7%（`-3.13 pp`, Holm `p = 0.013`，动态碰撞 `+40.2%`）；`Undirected yield` 88.4%（净空 `p = 0.0095`） | `Single timescale` 为 91.6%（`+0.80 pp`, Holm `p = 0.398`，非显著；超时略多 14 vs 9），明确界定动态增益源于 M5 结构化承诺-后撤与有向让行 |
| **3D 闭环动作时延扫频（`heldout100`，500 场/方法）** | `0 ms`: **92.2%** · `100 ms`: **84.6%** · `200 ms`: **81.0%** | 全档位第一；在 `200 ms` 时领先 905 参数基础电路 `+3.3 pp`（77.7%），领先 CfC / 30k–32k GRU **`+9.6 至 +12.8 pp`**（68.2%–71.4%） |
| **空闲单核 CPU Pilot24 延迟** | 中位 **1.02 ms** / P95 **1.47 ms**（仅占 100 ms 控制拍 ~1%） | 相对同引擎 OpenVINO FP32 A\*+MPPI（6.54–24.2 ms）少 **20–153×** 运算量、快 **5.6–20.7×**；相比 905 参数基础电路仅增 `+0.013 ms` |
| **Go2-W 实机感知与硬件时延边界** | MID-360 离线因果回放 209 主决策 + 9 区域决策逐拍零误差；运动学穿越 11/11 | PandarXT-16 端到端实测 P95 延迟 **216–217 ms**；真机动态闭环 Pilot（路线 C）准备中 |

- **锁定终审 Release**：[drosonav-v2_2-blind300-final-2026-11-29](https://github.com/louielau0610/DrosoNav/releases/tag/drosonav-v2_2-blind300-final-2026-11-29) · [Gate 1 放行审计](https://github.com/louielau0610/DrosoNav/releases/tag/drosonav-v2_2-gate1-pass-2026-11-28)
- **RSS 2027 Stage-1 论文与工作进度**：[STAGE1_SUMMARY.md](STAGE1_SUMMARY.md) · [工作站交接与实机 Pilot](WORKSTATION_HANDOFF.md) · [Issue #2 追踪](https://github.com/louielau0610/DrosoNav/issues/2)

---

## 快速开始

在仓库根目录使用 Python 3.12。以下命令安装依赖、运行全部 85 项单元测试、验证冻结实机离线验收，并使用定稿 912 参数权重 `flynav_core_v2_s101.pt` 导出单拍 ONNX 与运行 Pilot24 闭环：

```powershell
$py = '.\.venv-go2\Scripts\python.exe'
& $py -m pip install -e ".[paper,paper-cpu]"
& $py -m unittest discover -s tests
& $py -m channel_competition.go2w_field_verify deployment/first_trial
& $py -m channel_competition.policy_runtime --checkpoint channel_competition/models/flynav_core/flynav_core_v2_s101.pt --output runs/drosonav/drosonav.onnx --motor-only
& $py -m channel_competition.paper_benchmark --suite pilot24 --controllers flynav_core_v2_s101 --backend openvino --workers 1 --output runs/drosonav/pilot24
```

在 CUDA 工作站独立复现 912 参数 5 种子 200 轮训练与锁定盲测：

```bash
python -m channel_competition.train_e2e --models flynav_core_v2 --seeds 101 202 303 404 505 --rounds 200 --device cuda --output runs/drosonav/training
```

更多模块结构、重训消融、时延扫频与单核计时入口见 [channel_competition/README.md](channel_competition/README.md)。

---

## 冻结基线与历史只读资产

`v37`、`v37_region`、`v38_full`、经典规划器（A\*+MPPI / DWA / APF）、905 参数基础电路权重（`flynav_core_s101..s303.pt`）、现场标定与 `deployment/first_trial` 保持只读，仅用于论文对照与回归验收。[冻结约定](AGENTS.md)
