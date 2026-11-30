# DrosoNav (`FlyNavCore`) 神经回路、训练与评测

[FlyNavCore](flynav_core.py) 是本仓库唯一维护的导航策略入口。每拍从延迟到达的对象轨迹、自运动状态和目标方位直接输出前进速度与偏航角速度。完整策略由五个显式因子分解的可微模块组成，部署含 **912 个参数、6 个显式递归张量（81 个状态标量）**（`fast`、`adaptation`、`sustained`、`intent`、`track_keys`、`track_mem`）。

| 模块 | 参数 / 状态 | 作用 |
|---|---|---|
| M1 感觉前端 | 26 / 0 | 64 列视网膜场与机身方向场编码距离、姿态净空探针、带符号运动流和预测占据。[SensoryFrontend](flynav_core.py) |
| M2 方向竞争与运动否决 | 17 / 1 (`η`) | 目标吸引、双尺度孔径与走廊净空、预测移动体运动否决及侧向持续意图共同形成方向分布。[DirectionalCompetition](flynav_core.py) |
| M3 目标比较 | 7 / 0 | 双侧 PFL3 偏转比较产生转向驱动，反目标通道提供正向制动。[GoalComparator](fly_navigation.py) |
| M4 镜像双侧运动回路 | 849 / 48 (`f, a, s`) | 每侧 8 个镜像共享单元经快/适应/持续态与释放门形成转向和纵动，并将动态预判制动与窄门静态制动解耦。[BilateralMotor](flynav_core.py) |
| M5 源定向承诺-后撤让行 | 13 / 32 (`κ, y`) | 逐轨迹保存让行记忆，结合有界承诺门宽、入口主动后撤与横穿尾侧转向微调，前向横穿让行而对后方追随保持静默。[TrackYieldModule](flynav_core.py) |

[规范模型目录](models/flynav_core/)同时保存：
- **定稿 912 参数五种子主权重**：`flynav_core_v2_s{101,202,303,404,505}.pt`（默认主线导出选用 `flynav_core_v2_s101.pt`）；
- **只读 905 参数基础电路与历史消融权重**：`flynav_core_s{101..303}.pt`、`u4/u16` 容量对照及轮足离线适配权重，仅保留供对照与复现。

## 训练与导出（200 轮等预算 + 抗时延域随机化）

以下命令均从仓库根目录运行（Python 3.12）。[PPO 训练器](train_e2e.py)在五阶段课程中引入动作延迟与卡尔曼速度估计滞后域随机化及净空余量奖励塑形，每个种子运行 **200 轮（3,276,800 次环境转移、12,800 次更新）** 并严格在固定第 200 轮终点评测。[训练代理与奖励](paper_proxy.py) · [课程与场景](paper_worlds.py) · [神经基线](gru_navigation.py)

```powershell
$py = '.\.venv-go2\Scripts\python.exe'
$model = 'channel_competition/models/flynav_core/flynav_core_v2_s101.pt'
$out = 'runs/drosonav'
& $py -m channel_competition.train_e2e --models flynav_core_v2 --seeds 101 202 303 404 505 --rounds 200 --device cuda --output "$out/training"
& $py -m channel_competition.policy_runtime --checkpoint $model --motor-only --output "$out/drosonav.onnx"
```

## 锁定盲测 `blind300`、时延扫频与单核计时

完整 8 方法 × 5 种子队列（含 `GRU+M2`、`GRU+M2 large (30k)`、`GRU+M2+MaxPool (32k)`、`CfC+M2` 及三项同预算重训消融）由 [workstation/run_v2_queue.py](../workstation/run_v2_queue.py) 统一调度；正式统计证据保存在 [evidence/flynav_core/v2_2_blind300/](evidence/flynav_core/v2_2_blind300/)。

```powershell
& $py -m channel_competition.paper_benchmark --suite pilot24 --controllers flynav_core_v2_s101 --backend openvino --workers 1 --output "$out/pilot24"
& $py -m channel_competition.paper_latency --models channel_competition/models/flynav_core --backend openvino --workers 1 --pin-performance-core --output "$out/cpu_latency.json"
```

## Go2-W 离线回放与实机接口

[go2w_shadow.py](go2w_shadow.py) 在 `--profile field-flynav-core --checkpoint <pt>` 下加载任意 `FlyNavCore` 权重（自动兼容 912 参数与 905 参数基础电路），记录因果提议与单拍耗时。[eval_go2w_sensitivity.py](eval_go2w_sensitivity.py) 在归档 MID-360 四障碍重建场景上执行 25 工况几何/执行器延迟扰动扫描。

## 冻结基线（只读回归）

`v37`、`v37_region`、`v38`、经典规划器、现场标定与 `deployment/first_trial` 保持只读。以下命令离线复核主决策 209 帧、区域决策 9 帧，误差须保持 `[0.0, 0.0]`。[冻结约定](../AGENTS.md)

```powershell
& $py -m channel_competition.go2w_field_verify deployment/first_trial
```
