# MaleCNS · FlyNavCore 神经避障

RSS 2027 路线 C 的 Go2-W 影子部署使用 v2.2 的 912 参数 s101 终模。15 W 四核档的独立预热、绑核采集和逐拍离线重放见[现场手册](workstation/go2w_pilot/README.md)。

Phase 2 按实测场地开独立会话，每个正式启动在[连续台账](workstation/go2w_pilot/trial_ledger.py#L21)中登记，并在该回合得到现场授权后单独启动执行器。

Go2-W 箱门模式用起点扫描识别两个门箱。行驶中，尺寸突然增大并覆盖门箱的检测另行跟踪，交给同一网络判断。D08 的逐指令回放及其局限见[箱门感知记录](workstation/go2w_pilot/README.md#箱门检测框异常)。

D08 的离线候选可用留存原始扫描复算感知，比较前向转弯与穿门参考点。当前结果为 240 拍中仍有 81 拍倒车。[全段倒车回放](workstation/go2w_pilot/README.md#d08-全段倒车回放)

FlyNavCore 是本仓库唯一维护的导航主线。策略用 64 列视网膜与机身方向场、延迟到达的对象观测和自身运动状态，每拍直接给出纵向速度与偏航角速度。五个可微模块直接组合在 `nn.Module` 中，MRO 深度为 2（FlyNavCore → nn.Module → object）。主模型有 **905 个部署参数、6 个显式递归张量**。足式 Go2 在 MuJoCo 中评价整车清场，轮足 Go2-W 使用现场记录驱动的离线运动学闭环。[回路实现](channel_competition/flynav_core.py) · [定稿权重](channel_competition/models/flynav_core/)

工作站接手从[恢复断点与训练 Handoff](WORKSTATION_HANDOFF.md)开始。私有发布包保留 P1 的两个最终权重、s303 断点及 342 个已完成回合。

## 定稿实测

| 条件 | FlyNavCore | 配对对照 |
|---|---|---|
| 足式 Go2，100 个未见场景 × 3 个训练种子 | 91、89、91 场通过，**90.3% ± 1.2%**（种子间样本标准差）。轮廓适配权重单独通过 94/100 | A* + MPPI 384 为 81.0%，50 个基础布局簇重抽 *p* = 0.033 |
| 同感知、同预算的两个 GRU | 完整模型通过 271/300 | matched 为 76.7%，large 为 71.7%。按种子与场景配对的 McNemar Holm *p* 分别为 7.5 × 10⁻⁶、3.2 × 10⁻⁸ |
| F4 动态折返与后方追近 | 48/60（80.0%） | MPPI 384 为 8/20（40.0%），按该家族 10 个基础布局重抽 *p* = 0.0031 |
| 单核 CPU，24 个 Pilot24 场景，OpenVINO FP32 执行 ONNX | 纯策略 **0.895 ms**，含因果编码 **1.492 ms** | MPPI 384 完整决策 **126.193 ms**，均值之比 **84.6×**。双侧 Wilcoxon *p* 为 1.19 × 10⁻⁷（24 场）与 4.88 × 10⁻⁴（12 对镜像均值） |
| Go2-W，足式主权重 s101 零微调，区域 MLP 参数为 0 | 因果四障碍穿越 **11/11**，预热接管 **7/8**，单障碍回线 **1/1** | domain 适配权重接管 8/8，穿越 6/11。s101 在历史冷启动短出口通过 4/11、原边界遮挡噪声通过 4/8 |

三个训练种子共享同一组 50 对镜像布局。轮足穿越按当前模拟位姿生成可见框，预热接管还消费接管前的真实传感帧。历史诊断使用原出口边界和冷启动条件。各协议的分母、置信区间和失败记录均可查阅。[足式主表](channel_competition/evidence/flynav_core/table1_main.json) · [结构消融](channel_competition/evidence/flynav_core/table2_ablations.json) · [轮足迁移](channel_competition/evidence/flynav_core/table3_go2w_pure_neural.json) · [学习曲线](channel_competition/evidence/flynav_core/learning_curves.json)

## 快速开始

在仓库根目录使用 Python 3.12。以下 PowerShell 命令安装项目、运行单测、导出主策略，并用冻结的 s101 权重跑足式闭环。输出进入本地 `runs/flynav_core/`。

```powershell
$py = '.\.venv-go2\Scripts\python.exe'
& $py -m pip install -e ".[paper,paper-cpu]"
& $py -m unittest discover -s tests
& $py -m channel_competition.policy_runtime --checkpoint channel_competition/models/flynav_core/flynav_core_s101.pt --output runs/flynav_core/flynav_core.onnx --motor-only
& $py -m channel_competition.paper_benchmark --suite pilot24 --controllers flynav_core_s101 --backend openvino --workers 1 --output runs/flynav_core/pilot24
```

独立复现主模型的三种子 PPO 训练时，使用 CUDA 环境并单独指定输出目录。课程、GRU 对照、正式评测与制图命令见[模块说明](channel_competition/README.md)。

RSS Stage-2 的 M2 特征对照、从头重训消融、ORCA 和碰撞锥安全滤波器共用同一足式仿真入口。训练、heldout100 与单核 Pilot24 的复现命令见 [P1 实验说明](channel_competition/README.md#rss-stage-2-核心机制与动态避障)。

```powershell
& $py -m channel_competition.train_e2e --models flynav_core --seeds 101 202 303 --device cuda --output runs/flynav_core/training
```

## 冻结基线（只读对照）

v37、含区域读出的 v37_region、v38_full、A* + MPPI、A* + DWA 与 APF 只用于论文对照和回归。现场验收资产与原标定一并冻结。以下命令离线复核主决策 209 帧、区域决策 9 帧，两段前进与偏航最大误差均应为 `[0.0, 0.0]`。[现场回归入口](channel_competition/go2w_field_verify.py) · [冻结约定](AGENTS.md)

```powershell
& $py -m channel_competition.go2w_field_verify deployment/first_trial
```
