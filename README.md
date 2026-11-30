# DrosoNav

**DrosoNav** 是本仓库唯一维护的动态足式导航策略（PyTorch 核心类保留 `FlyNavCore`，兼容全部已有权重）。策略从延迟到达的局部障碍物轨迹、目标方位和机身运动状态中，每拍以 **~1 ms 单核 CPU** 延迟直接输出前进速度和偏航角速度，挂接在冻结的 50 Hz 四足步态控制器之上。[策略实现](channel_competition/flynav_core.py)

五个显式因子分解的可微模块分别负责局部感知（M1）、孔径竞争与运动否决（M2）、双侧目标比较（M3）、镜像双侧转向回路（M4）与源定向承诺-后撤让行（M5）。完整策略仅含 **912 个部署参数**，以 **6 个显式递归张量（81 个状态标量）** 保存跨拍状态。[定稿五种子权重](channel_competition/models/flynav_core/) · [锁定 blind300 证据](channel_competition/evidence/flynav_core/v2_2_blind300/)

## 训练与锁定盲测评估

项目使用 Python 3.12。训练采用五组独立种子（`101 / 202 / 303 / 404 / 505`），每个种子在带动作延迟与卡尔曼速度估计滞后域随机化的五阶段课程中运行 **200 轮（3,276,800 次环境转移、12,800 次优化器更新）**，并严格在固定第 200 轮终点评测。在 CUDA 工作站可执行以下命令复现：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[paper,paper-cpu]' pytest
python -m channel_competition.train_e2e --models flynav_core_v2 \
  --seeds 101 202 303 404 505 --rounds 40 --profile v2 \
  --device cuda --output runs/drosonav/training
```

在 12-DOF Unitree Go2 3D MuJoCo 锁定未见盲测集 **`blind300`**（3 个全新布局种子、150 个独立基础布局 × 2 镜像 × 5 种子 = **1,500 场/方法**）中，**DrosoNav** 取得以下核心实测（2026-11-30 统一进度）：

- **锁定盲测安全通过率**：**1,362/1,500（90.8% ± 1.0%）**，150 布局分层簇自助法 95% CI 为 **`[87.8%, 93.7%]`**，跨 3,000 场评测保持 **0 撞墙、0 摔倒**；
- **对比等预算现代神经基线（共享相同 M1+M2 前端）**：全面领先 `CfC+M2 (1.2k)`（77.4%）、`GRU+M2 (1.2k)`（77.3%）、`GRU+M2 large (30k)`（74.1%）与 `GRU+M2+MaxPool (32k)`（74.1%）**+13.4 至 +16.7 pp**，锁定 7 项 Holm 校正全员 **`p = 0.0007`**；
- **对比 905 参数基础电路（3 种子，900 场）**：通过率提升 **+7.8 pp**（83.0% → 90.8%，`p = 1e-4`），全回合平均净空翻倍（**81.7 → 165.2 mm**，`p = 1.13e-18`；安全回合 196.6 mm，共通过配对 `+79.5 mm`）；
- **3D 闭环动作延迟扫频（`heldout100`，500 场/方法）**：`0 ms`: **92.2%**、`100 ms`: **84.6%**、`200 ms`: **81.0%**，全档第一；
- **空闲单核 CPU Pilot24 延迟**：中位 **1.02 ms** / P95 **1.47 ms**（仅占 100 ms 控制拍 ~1%）。

[锁定 blind300 审计报告](channel_competition/evidence/flynav_core/v2_2_blind300/AUDIT_REPORT.md) · [完整汇总表](channel_competition/evidence/flynav_core/v2_2_blind300/V2_REPORT.md) · [机器可读终审 JSON](channel_competition/evidence/flynav_core/v2_2_blind300/v2_summary.json)

## 现场感知证据与协作入口

旧机 MID-360 实机记录已验证因果离线回放（209 主决策 + 9 区域决策逐拍零误差）及 25 工况运动学灵敏度扫描；新机 PandarXT-16 端到端静态延迟为 **216–217 ms（P95）**，真机动态闭环 Pilot（窄门 / 斜向横穿 / 后方追随）正在推进。[训练、对照实验与论文进度（Issue #2）](https://github.com/louielau0610/DrosoNav/issues/2)

导出、仿真评测和离线回放命令见[模块说明](channel_competition/README.md)。完整工作站多基线队列、终审归档与论文源码分别位于：
- [工作站完整分支 `feat/drosonav-v2`](https://github.com/louielau0610/DrosoNav/tree/feat/drosonav-v2)
- [锁定 `blind300` 终审 Release](https://github.com/louielau0610/DrosoNav/releases/tag/drosonav-v2_2-blind300-final-2026-11-29) · [Gate 1 放行审计 Release](https://github.com/louielau0610/DrosoNav/releases/tag/drosonav-v2_2-gate1-pass-2026-11-28)
- [RSS 2027 论文仓库 `DrosoNav-paper`](https://github.com/louielau0610/DrosoNav-paper)
