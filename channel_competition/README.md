# v37 网络与训练

## FlyNavCore 论文实验

Round 3 的 [PPO 训练器](train_e2e.py#L136) 使用策略自身的高斯动作分布、重放的意图创新和 Huber 价值损失。每个种子按 5 个阶段各训练 26 轮，每轮收集 64 × 256 个转移，执行 4 个优化 epoch。第一个阶段包含空场目标、单障碍和简单双墙或慢速横穿。[终止奖励](paper_proxy.py#L367) 仅在成功时清零下一状态的剩余距离。原地停留的时间代价高于有界距离产生的折扣收益。验证每个起点只计首次回合，最长 54 秒。

[局部走廊估计](flynav_core.py#L162) 使用每列左右各 4 个邻居计算体宽净空。单位群体消融先压缩为一个平面方向，再施加意图偏置。[姿态通道](flynav_core.py#L91) 同时比较平移和转角的净空，两种 GRU 也接收这四个额外感受值。训练、验证验卷记录、逐回合清单和独立的计算时间测量保存在 [Round 3 实验目录](../runs/paper_v3/)。

图表的安全通过指标为车尾越过初始障碍区域和当前所有障碍，期间无 MuJoCo 接触、足迹越界或过度倾斜。Go2-W 实验采用采集框重建、底盘响应拟合和离线闭环，使用独立的几何净空与回线判据。

Round 3 的三个主权重在同一套 100 个正式布局上通过 91、89、91 场，其中静态杂波合计 58/60，竞争墙 60/60，折返与追近 48/60。种子 101 完整回路通过六个紧迫追近条件，全局降速发生六次追尾。单位方向消融与完整回路在竞争墙均为 20/20。主模型有 905 个部署参数、6 个递归张量。在逻辑核 0 的五布局串行闭环中，OpenVINO FP32 执行 ONNX 的策略均值为 0.948 ms，含因果编码为 1.606 ms，MPPI 384 为 128.434 ms。同一主权重的 ONNX Runtime CPU 策略均值为 2.125 ms。轮足额外四次 PPO 适配中，四障碍最高为 5/11，遮挡噪声最高为 4/8，各权重单障碍回线均为 1/1。[正式权重](models/flynav_core/paper_v3/) · [串行计时](../runs/paper_v3/cpu_latency.json) · [审计与统计](../runs/paper_v3/audit.md) · [逐例失败轨迹](../runs/paper_v3/failure_cases.md)

Round 2 种子 101 的 209.7 万步主预算权重在 Pilot24 通过 23/24，同布局的 40 个足式回合通过 21 个，代理验证通过 18/40。追加末段进场课程后，代理通过 19/40，Pilot24 通过 22/24。该轮四障碍、遮挡噪声和单障碍回线分别通过 5/11、4/8、1/1。[Round 2 审计](../runs/paper_v2/audit.md)

### 实现入口

| 阶段 | 入口与职责 |
|---|---|
| 共享感觉 | [SensoryFrontend](flynav_core.py#L37) 编码 64 列视网膜场、机身膨胀场和归一化有符号运动。小范围平移与旋转感受估计矩形车身角点净空。 |
| 方向与运动 | [DirectionalCompetition](flynav_core.py#L162) 保留方向群体一阶和二阶矩，通过车尾到墙端的相对进展延续绕行意图。[GoalComparator](fly_navigation.py#L23) 产生偏转 PFL3 与共同 PFL2 信号。[BilateralMotor](flynav_core.py#L349) 用瞬态、适应和持续群体控制转向、释放及推挽纵动。 |
| 对象让行 | [TrackYieldModule](flynav_core.py#L491) 按因果关联键保存每个对象的接近、背景和让行记忆。停车余量的正证据和时序迟到证据共同作用。前方横穿轨迹线的对象连续减弱上游正前进驱动。 |
| 策略 | [FlyNavCore](flynav_core.py#L579) 直接继承 PyTorch Module，状态为 `fast`、`adaptation`、`sustained`、`intent`、`track_keys`、`track_mem`。[BodyAwareGRUNetwork](gru_navigation.py#L15) 对相同的 64 列和跟踪槽实施共享投影及循环读出。 |
| 训练 | [train_e2e](train_e2e.py#L299) 以 256 步采样、32 步循环块和四个 PPO epoch 训练。[共享 critic](flynav_core.py#L139) 读取自车、扇区距离、姿态和运动对象。[课程](paper_worlds.py#L231) 依次覆盖静态及竞争墙、横穿及停滞、折返及后方追近、密集混合。[代理](paper_proxy.py#L134) 负责噪声、延迟、遮挡、机身尺寸、响应和环境代价。[短出口适配](train_e2e.py) 在合成轮足近角起点和约 30% 足式复习场景上运行相同 PPO。 |
| 足式闭环 | [build_navigator](bio_simulation.py#L54) 接入视觉运动估计、控制器及经典基线。[paper_benchmark](paper_benchmark.py#L537) 预设 `pilot24`、开发校准集 `calibration100`、固定验证布局的物理复核 `validation40` 和正式集 `heldout100`，保留轨迹、接触几何、决策时间和消融配置。 |
| 轮足离线 | [Go2WShadow](go2w_shadow.py#L46) 接入 `field-flynav-core`。[eval_go2w_pure_neural](eval_go2w_pure_neural.py#L219) 对 11 个有效条件和一个初始重叠条件逐回合冷启动，另运行遮挡、噪声和单障碍回线。 |
| 证据 | [统计](paper_statistics.py) 计算 Wilson 区间、配对 McNemar 和 Wilcoxon 检验。[图表](paper_figures.py) 从实测轨迹选择成对例证，输出 300 DPI PNG、PDF 和 SVG。[串行延迟](paper_latency.py#L9) 在相同五个物理布局按每次实际决策计时。[审计](paper_report.py) 汇总验收和失败几何。 |

### 复跑

Round 3.5 使用封存权重。主表保留 Round 3 的 2,300 条整程记录，追加种子 101 去意图的 100 条。去意图通过 92/100，竞争墙与完整回路均为 20/20。统计同时给出按种子和场景配对的两个 GRU 对照，以及按基础布局保留镜像的 10,000 次成簇重抽。轮足新协议中，主权重在当前位姿可见的四障碍穿越通过 11/11，阴影预热接管通过 7/8。历史冷启动为 4/11。新协议同时改变了观测来源和纵向余量，两个协议的分差不能单独归因于某一项。[逐方法协议结果](evidence/paper_v1/table3_go2w_pure_neural.json) · [原始 Round 3 汇总](../runs/paper_v3/round35/original/)

在全部 24 个 Pilot24 布局的绑核串行计时中，OpenVINO 执行主策略平均 0.895 ms，含编码的完整决策为 1.492 ms，MPPI 384 为 126.193 ms。配对双侧 Wilcoxon 检验在 24 场上为 1.19 × 10⁻⁷，在 12 组镜像均值上为 0.000488。[完整单核计时](../runs/paper_v3/cpu_latency.json) · [上一轮五布局计时](../runs/paper_v3/round35/original/cpu_latency.json)

```powershell
python -m channel_competition.paper_benchmark --suite heldout100 --models runs/paper_v3/trained_models --backend openvino --workers 6 --resume --output runs/paper_v3/heldout100
python -m channel_competition.eval_go2w_pure_neural --extend-round3 runs/paper_v3/round35/original/go2w_episodes.json --archive runs/paper_v3/go2w_region_eval/four_obstacles_jWXKJ1 --backend openvino --output runs/paper_v3/round35/field
python -m channel_competition.paper_latency --models channel_competition/models/flynav_core/paper_v3 --backend openvino --workers 1 --pin-performance-core --include-ablations --output runs/paper_v3/cpu_latency.json
python -m channel_competition.paper_statistics --benchmark runs/paper_v3/heldout100/benchmark_summary.json --go2w runs/paper_v3/round35/field/go2w_episodes.json --curves runs/paper_v3/round35/original/evidence/learning_curves.json --transfer-reference runs/paper_v3/round35/original/evidence/table3_go2w_pure_neural.json --latency runs/paper_v3/cpu_latency.json --output runs/paper_v3/evidence
```

在仓库根目录使用 `.venv-go2\Scripts\python.exe`。训练与统计使用项目的 `paper` 可选依赖，单线程 OpenVINO 后端另需 `paper-cpu`。Round 3 的命令如下。基准的模型目录使用 `方法_s种子.pt` 命名的权重。

```powershell
python -m channel_competition.train_e2e --output runs/paper_v3 --resume
python -m channel_competition.paper_benchmark --suite heldout100 --models runs/paper_v3/trained_models --backend openvino --workers 4 --output runs/paper_v3/heldout_reproduction
python -m channel_competition.paper_latency --models runs/paper_v3/trained_models --backend openvino --include-ablations --workers 1 --pin-performance-core --output runs/paper_v3/cpu_latency.json
```

贴墙适配额外使用合成四障碍与足式复习场。传入 `train_e2e --egress-checkpoint` 开始适配，增加 `--partial-wheel-returns` 可在训练时模拟不完整可见轮廓，并用考虑机身朝向和平移的[位姿距离](pose_potential.py)计算奖励。轮足对照 `--bilateral-sweep` 让左、右侧分别响应前移或后移并转向时损失的净空，再合成纵动和转向。两个通道共用原有姿态增益。`--wide-wheel-domain` 额外采样全角度矩形，在三分之一轮足场景提供完整无噪声框。每个适配权重另行评测足式与轮足闭环。

以下命令用于复现 Round 2 的既有开发记录。

```powershell
python -m channel_competition.train_e2e --output runs/paper_v2/corrected --seeds 101 --models flynav_core gru_large gru_matched --resume
python -m channel_competition.eval_go2w_pure_neural --checkpoint runs/paper_v2/corrected/train/flynav_core/seed_101/selected.pt --methods flynav_core --output runs/paper_v2/field_corrected
python -m channel_competition.paper_benchmark --suite calibration100 --families returning_and_rear --controllers v38_full astar_dynamic_mppi --workers 4 --output runs/paper_v2/f4_reproduction
python -m channel_competition.train_e2e --approach-parent-dir runs/paper_v2/corrected --output runs/paper_v2/approach_training --models gru_large flynav_core gru_matched --seeds 101 --rounds 16 --resume
python -m unittest discover -s tests
python -m channel_competition.go2w_field_verify deployment/first_trial
```

Round 2 的每个主训练预算为 2,097,152 个代理转移、8,192 次更新。策略与 critic 均只接收当前因果观测及循环状态。训练奖励使用静态障碍测地距离差，终止吸收态势能为零。相同种子在各方法间共享布局、传感噪声和探索随机流。每次 PPO 重放同一意图创新和持续动作噪声，按独立高斯动作的条件密度计算比率。验证只统计每个起点的首次终局。末段进场续训对三个方法使用相同的合成进场位姿、全程复习比例和时间与进展代价，累计到 3,145,728 个转移。足式续训以起点至目标的方向计算车尾净空，轮足按场地 x 轴清场。全程验证保留初次固定的代理口径。追加训练曲线保留父权重的交互计数。

种子 101 的 Round 2 模型位于 `models/flynav_core/paper_v2_screening/`。其中方法名加 `_s101.pt` 对应 209.7 万步主预算，`_s101_approach.pt` 对应追加课程，`flynav_core_egress_s101.pt` 对应轮足适配。全量实验使用通过开发验收的权重。用 `--models` 指定含 `方法_s种子.pt` 的目录，执行 `paper_benchmark --suite heldout100` 和 `paper_latency --workers 1 --pin-performance-core`，再将串行计时 JSON 以 `paper_statistics --latency` 加入 Table 1。消融共享种子 101 的权重，容量模型独立训练。Round 1 的既有权重可由兼容读取器载入。开发审计支持 `paper_figures --development-root runs/paper_v2 --output runs/paper_v2/figures`，图题注明 Pilot24、代理验证或开发校准集。

也可使用 `python -m channel_competition.policy_runtime --checkpoint <模型.pt> --output <执行图.onnx>` 单独导出。需要纯部署图时加 `--motor-only`，该图仅返回动作和下一拍循环状态。离线 `go2w_shadow` 的 `field-flynav-core` 配置接受 `--checkpoint` 和 `--runtime`，指定 `--backend openvino` 即可使用与正式评测相同的 ONNX 执行后端。

Go2-W 的四障碍条件来自三种重启位姿和四种观测或轮廓模式，原始重叠条件单独报告。现场重放和离线运动学仿真使用建议指令；实车运行需单独授权。

## 一次决策怎样产生

1. `BioNavigator` 将最多八个检测框转到机身坐标，每个槽编码十二项观测和一个跟踪身份。身份随对象移动，按距离重排槽位时也能接续运动历史。[感知编码与递归状态](bio_navigation.py#L95)
2. 方向群体结合目标方向、可见表面和机身尺度估计局部行进方向。快速与持续活动共同驱动前进和转向。[方向感觉场](spatial_navigation.py) · [方向群体与动作读出](fly_navigation.py)
3. 运动背景和接近活动按跟踪身份更新；横穿、让行及墙端感觉调节相应对象的响应。v37 的早期意图收缩随当前观测重算，最后一层保留已学到的横穿前进读出。[逐对象历史](object_motion.py) · [横穿响应](crossing_choice.py) · [墙端意图](passage_intent.py) · [v37 最终通路](passage_recovery.py#L11)

## 复现训练

`data/readout_training.npz` 保存最后一轮拟合用过的决策状态、意图、刷新事件和动作目标。训练从发布权重复用冻结主干，将早期意图的两个标量和横穿前进的两组参数恢复为原始初值，再分别做 90 次 Adam 更新。输出目录包含 `v37.pt` 和 `fit.json`。这能重现发布版的最后一轮局部训练；训练前的历史探索可从 Git 历史查阅。[训练实现](train.py#L41) · [训练数据](data/readout_training.npz)

## 仿真与实机回放

足式实验用车身完整离开障碍区作为通过条件，分别记录实际接触、越界、过度倾斜和完成时间。5 cm 保守包络只用于预警。场景文件包含布局、感知种子和意图种子。添加 `--record-video-states` 可保存关节与场景状态；安装 `python -m pip install -e ".[video]"` 后，可用 `python -m common.go2.simulation_video EPISODE.npz --output replay.mp4` 渲染该次运行。[仿真循环](bio_simulation.py#L53) · [完成判据](../common/go2/completion.py)

Go2-W 单障碍回放使用首次实机采集的 240 帧感知输入和固定意图种子，核对全部 209 个决策时刻的速度、转向和路线阶段。四障碍回放另核对两段采集片段的 9 次决策。[逐帧核对](go2w_field_verify.py#L25) · [参考记录](../deployment/first_trial)

## 四静态障碍区域读出

`field-v37-region` 加载 v37 并沿用目标、危险和受阻侧向意图三个增益 2.5、10.0、7.5。新增读出在 20 个重建及扰动布局上用离线规划动作监督训练，另用带噪检测训练短出口读出。运行时把当前跟踪框编码为路线坐标下的局部表面距离，结合原网络的纵向和转向输出、车体投影、车尾距出口的距离及剩余场地求出两个动作。车体中心已越线时，直行方向的扫掠净空和转身能腾出的车尾距离分别调节纵向和转向。在线输入不含训练地图或规划动作。[区域读出](region_readout.py) · [现场配置](go2w_shadow.py) · [动作与递归反馈](bio_navigation.py)

开发记录 `four_obstacles_jWXKJ1` 用于拟合身体响应和重建障碍轮廓。逐帧实测跟踪框下，从起点、21.01 秒、31.11 秒分支的整车通过时间分别为 9.40、3.30、3.55 秒。额外意图种子的通过数从 5/8 提高到 8/8，带遮挡和测量噪声的闭环通过 8/8。21 秒宽框分支的模拟停车后，车尾仅越线 3.8 毫米。第三、第四障碍的轮廓、实际接触和停车净空仍需实测。[逐条件结果及初始重叠记录](evidence/go2w_v37_region_02.json)

复跑包包含该次采集所用的 472 帧感知输入、414 条策略输出和 394 条已下发指令的时间及动作。安装仓库后，在仓库根目录解到新的实验目录，再运行主比较。输出的 12 行与证据文件中的 `final_checks.egress_main.runs` 对应。[复跑与续训包](data/go2w_region_02.zip)

```sh
python -m zipfile -e channel_competition/data/go2w_region_02.zip runs/region-02-archive
python runs/region-02-archive/region_repair/verify_deployed.py runs/region-02-archive/four_obstacles_jWXKJ1 runs/region-02-archive/main.json --candidate-only
```

续训从解压后的 `region_repair/` 开始。`general_final.pt` 和 `terminal2.pt` 分别是发布读出的常规与短出口分支，目录内含当时的监督样本、训练源程序和已有布局参数。`learn.py fit` 使用 CUDA，可通过 `--init` 载入对应分支。新候选请使用新的输出文件。

## 冻结回路的机制实验

2026-11-23 的 `mechanism_01` 冻结发布权重，主干使用原 v37 增益。释放门通过持续时间常数控制下一拍的状态更新。瞬态转向取快速活动减去适应活动，持续群体同时参与纵向动作。持续绕行意图另行采样。果蝇 DNa02 和 DNa01 的转向动力学差异有实验支持，这里的门控连接、具体时间常数和意图刷新是机器人设计。[回路实现](fly_navigation.py#L269) · [DNa 转向实验](https://pmc.ncbi.nlm.nih.gov/articles/PMC12279373/)

足式 Go2 的三类任务使用固定布局、事件时刻和共同随机数，从相同前缀开始干预。54 个开发回合中，原门、慢门和快门均通过 15/18。九次超时全部出现在横穿物始终停在原位的条件。四个预留条件另跑八回合，原门与固定门均通过 4/4。固定值 0.24 只用单障碍实机记录拟合。原门会改变动作，但本轮的任务结果支持固定中间速度可以解释大部分表现。独立的 Go2-W 运动学比较中，相同增益和区域目标下，完整区域策略通过 4/4，旁路区域读出通过 1/4。

PFL 角度扫描发现，共同调制会增强部分大误差下的左右差，前进制动的效应可独立测得。后续优先以新方向误差条件比较普通误差调度增益。本轮未开展 GRU、滞回或策略重训。协议、62 个足式回合、8 个 Go2-W 运动学分支与 PFL 扫描保存在[实验数据](evidence/v37_mechanism_01.json)。完整机制轨迹保存在工作区的 `runs/mechanism_01/`。[PFL 比较实现](fly_navigation.py#L46) · [PFL 生理与行为实验](https://doi.org/10.1038/s41586-024-07039-2)

### 局部方向群体怎样影响转向与纵向运动

`mechanism_02` 沿发布权重的继承链分开记录了两次 PFL 比较。第一次比较全局目标，早期驱动进入意图提议，已有日志 `pfl_columns` 和 `pfl2_gain` 对应此处。意图形成后，64 列局部方向活动的一阶矩经有界归一化，进入第二次 PFL 比较并替换动作通路中的目标投影与制动量。转向使用原始 PFL2 共同活动，前进与后退使用它扣除完全对齐响应后的非负值。合向量在车头方向的投影另行驱动纵向动作。[发布类加载](bio_navigation.py#L85) · [全局目标](fly_navigation.py#L207) · [局部群体](fly_navigation.py#L621) · [有界读出](fly_navigation.py#L1207) · [比较器](fly_navigation.py#L45) · [动作合成](fly_navigation.py#L706)

同方向下减弱群体合向量，45° 和 135° 的纠偏均减弱，但前者的纵向抑制增大、后者减小。对齐时的支路互换显示，直接纵向投影解释了该条件下大部分减速。给定相同一阶矩，二阶矩从 −0.22 变为 +0.22 对十拍动作没有可测影响。18 个预定足式闭环全部通过。两个竞争条件的弱四分位中，仅把局部 PFL 方向提升至单位长度，同状态转向指令平均绝对变化为 0.172 和 0.132 rad/s。八个历史条件追加回合中，两个版本都在静止条件超时、启动条件通过。八系数普通读出近似了局部转向和制动函数，竞争镜像中仍出现 2.78 秒的整程用时差。研究产物位于 `runs/mechanism_02/`，包含协议、逐拍输入、冻结干预、实际身体轨迹及复现入口。[逐条件证据与实验边界](evidence/v37_mechanism_02.json)

### 持续意图怎样利用方向群体的形状

`mechanism_03` 检验了方向合向量对意图偏置的响应。意图先在 64 列方向活动上施加相对于目标的侧向偏置，随后才池化局部群体。若以单位向量 u 表示方向列、以 n 表示相对目标的侧向，则合向量对小幅偏置的导数为 Cov(u)n。该协方差由一阶与二阶圆周矩决定。两个状态可以给出相同的当拍读出，却对下一次相同的意图变化作出不同响应。[意图加权与群体读出](fly_navigation.py#L621) · [送入比较器的有界向量](fly_navigation.py#L1207)

从 10 条自然轨迹的 234 个抽样状态中选到 5 对条件。固定接收状态、给两种分布施加同一小扰动，配平一阶矩后的转向响应差中位数为 0.03835 rad/s，同时配平二阶矩后为 0.000067 rad/s。五对中唯一明显的短程通行几何差异依赖障碍随后启动，选中时刻的启动与静止观测完全相同。12 个足式闭环中，保留方向协方差的局部近似更接近原回路在两个竞争通道的早期车体转动。三个版本均通过竞争通道，均未解除两个旧超时。发布权重冻结。脚本和完整成果在 `runs/mechanism_03/`，复现归档位于工作区 `archives/v37_intent_shape_mechanism_03.zip`。[配对、全部回合与决策](evidence/v37_mechanism_03.json)

### 真实意图能否形成稳定绕行

`mechanism_04` 从远墙、偏置墙、竞争墙及其镜像的六个新自然前缀出发。在后续物理分支开始前保存预测，直接改变采样后的原始意图并控制撤回时间。危险活动和意图饱和决定送到方向群体的实际偏置。经旧数据标定的普通对照先压缩零意图分布，再用同一危险活动和原始意图修改合向量。[真实意图与递归状态](fly_navigation.py#L501) · [群体调制与动作投影](fly_navigation.py#L621)

36 个首批闭环中，形状预测器和先压缩预测器均命中 6/6 的短时强弱排序（含两个平局）和 4/6 的响应类别。形状预测器对提前稳定过首墙的判断为 0/6。竞争墙原向及镜像中，在强方向保持意图 1.6 秒，原结构相对参考的侧移为 0.372、0.308 米，先压缩版本为 0.166、0.194 米。撤回意图并统一感觉后，持续群体保留了部分转向，快速与适应群体的合并效应方向相反。追加 10 个闭环中，将强方向从 1.6 延长至 5 秒增加了朝墙端位移，两个镜像均未清墙。46 个分支共 12 次安全通过、34 次超时，未见实际接触、越界或过度倾斜。冻结权重与原始观测保存在复现包，完整报告位于 `runs/mechanism_04/results.html`。[事前预测、全部分支和状态交换](evidence/v37_mechanism_04.json)

### 车头朝向墙端时为什么会倒车

在两个竞争墙投影翻负的分叉点，只交换真实侧向意图，保持当前观测和递归状态，纵向投影分别从 −0.688、−0.752 回到 +0.642、+0.316。另一处入口的真实意图保持相同，将同一检测框的中心换成约 4.7 厘米外的先前估计，就使速度从 −0.120 变成 +0.113 米/秒。[局部方向的纵向投影](fly_navigation.py#L1207) · [有符号驱动与前后动作读出](fly_navigation.py#L706)

三个新布局及镜像产生八个共同前缀。预报封存后的 36 条足式分支中，偏置墙、中间墙 20/20 安全通过，竞争墙 16/16 超时。两个翻负分叉只在纵向通路保留先前场地方向 1.6 秒，相对原版多移动 0.409、0.596 米，整车横向包络离所选墙端仍差 0.732、0.672 米。中间墙右镜像多移动 0.205 米，稳定过首墙反而晚了 0.92 秒。所有对照沿用原版转向、意图采样和倒车权限。入口时速度反馈与学习纵向读出的独立干预对短时侧移均很小。历史匹配命中 23/28 个干预效应类别，全部猜相近可命中 21/28。结果支持区分反转来源，尚不足以把短时方向保持纳入发布模型。[预报、分支、归因和适用边界](evidence/v37_mechanism_05.json)

### 横穿对象的让行记忆何时影响动作

发布回路按照跟踪身份取回该对象的让行历史，比较衰减后的历史与当前运动证据，取较大值并按对象是否仍处于相遇范围调节。保留下来的活动可以抑制网络额外产生的横穿前进响应。原始横穿案例的 2.24 秒，当拍触发已足以补回较弱的历史；2.54 秒触发减弱后，单独交换这个对象的让行记忆，就能使两条分支的纵向指令都变号。[让行触发及跨拍保持](crossing_choice.py#L67) · [发布版的纵向作用](passage_recovery.py#L56)

四个布局及镜像的 12 个预定条件产生 9 个自然倒车前缀。27 个主批分支中，13 个安全通过、12 个超时、2 个实际接触。短期几何与持续时间的联合预测命中 5/9，一律预报未过预定阈值可命中 8/9。唯一改变安全结局的横穿条件中，短时取消负速度使前进响应持续；原始回路在 23.30 秒安全通过，置零分支在 3.079 秒撞上横穿物。互换速度与转向的回放将接触定位到这段纵向指令。只给置零分支换入较强的对象让行记忆，首次接触推迟至 5.255 或 5.600 秒，仍未安全通过。相位提前 0.25 秒时两条分支都通过，推迟时未触发预定倒车。主批、3 条指令回放、2 条相位分支及 4 条单次记忆交换分别计账，整轮未训练。完整报告和原始轨迹位于工作区归档 `archives/v37_reverse_yield_mechanism_06.zip`。[分叉预报、状态干预及全部结果](evidence/v37_mechanism_06.json)

### 第二次相遇时的逐对象历史

冻结发布主干，在三个折返日程及其镜像、一个匹配直行日程及其镜像上运行。五个折返和一个直行形成合格前缀。由旧轨迹标定的规则提前判对六个状态对同对象让行干预的强弱。斜向折返两例的额外前进通路都活跃，把让行活动从 0.25 增至 0.75，单步前进指令分别下降 0.139 和 0.541 米/秒。其余四个状态的变化均小于 0.01 米/秒。原版、普通滤波器、仅用当拍证据和只让旧值衰减，在六个分叉上各自安全通过相同的四个条件。

斜向左例在识别折返时清除之前的记忆，0.30 秒后的指令仅变化 0.0001 米/秒；跳过折返线索开始时的三次新写入，前进指令增加 0.080 米/秒。右例的通路同样敏感，自然写入却很小。两个斜向镜像从各自同一前缀接受三拍 0.25 或 0.75 的让行活动，低剂量均接触，高剂量均安全通过。前 0.4 秒平均实测车速分别由 0.375 降至 0.217、由 0.431 降至 0.245 米/秒，转向也有变化。恒速外推正确预测车速次序，却把两个安全分支也判为包络重叠。一般折返右例在入组前已接触，匹配直行右例一次通过。共计 24 条主分支、10 条追问分支和 2 个未入组整程，均为足式仿真。[预报、全部分支及截尾结果](evidence/v37_mechanism_08.json)

### 折返与追近时该撤回哪一股前进驱动

第 11 轮只在实验副本上改变计算。四个新布局及各自镜像共八个条件，从检测到运动线索的共同物理、观察与神经状态分叉。主批各版本均增强目标最早三拍的让行写入。参照安全通过 6/8，以该对象的有效撤回强度调节上游正向驱动两拍通过 7/8，最大程度撤回对象自身通行增量通过 6/8，将最终正向指令置零两拍通过 5/8。两拍的起点为识别线索后 0.10 秒。两种内侧折返原本都已后退，按来源减弱与参照的完整轨迹逐拍相同。

斜向折返左例的追加对照中，发布版的有效撤回为零，单独延伸其作用位置仍在 5.563 秒接触。三拍增强写入将撤回强度提高至 1，目标自身的通行增量归零。上游在第二拍仍给出 +0.269 米/秒，6.223 秒左前足端接触。在这拍也按同一对象证据减弱上游正向驱动，纵向指令降至 −0.003 米/秒，19.26 秒通过，局部最小净空 3.34 厘米。将最终正向指令置零也救回该例。右侧斜向折返的所有受测版本仍接触。

两个后方追近条件原可通过，统一压掉正向指令两拍均造成后腿接触。统一压掉六拍时，两个横穿和两个追近条件全部接触；追加等长的按来源调节，四例均通过。右侧追近的参照净空为 8.72 厘米，按来源调节六拍后降至 3.77 厘米。预测未来一拍的动作来源命中 6/8，与直接沿用当拍来源相同；两拍命中 7/8，沿用当拍为 6/8。对两次一拍误判做固定状态回放，左例仅替换目标速度即可纠正，右例同时替换目标位置与速度才在这组局部对照中纠正。样本为四组布局与时序，36 条主批及两组各 4 条追加足式分支。逐条件预测、整程轨迹、复跑脚本与报告收于工作区 `archives/v37_source_transfer_mechanism_11.zip`。[全部分支及预测错误](evidence/v37_mechanism_11.json)

### 足端净空与前进驱动来源

第 10 轮以第 09 轮两个早三拍分支为参照。原左例首次实际接触是左前足端球与折返箱体，小腿杆和机身当时分别仍有 21 和 139 毫米净空。从相同状态保留转向、加强后退六拍，左例通过但最小净空只有 1.95 毫米；同时把转向指令置零，首次接触转移到机身前端。四项几何重放和 1 毫秒表面距离记录给出了实际转向、腿姿和障碍运动对足端净空的作用。

在较早的两次决策中，最大程度撤回该对象的额外前进响应，左例仍由上游驱动前进。以该对象的有效纵向撤回强度调节传入的正向驱动，左例在 18.54 秒安全通过，相遇期间最小净空 13.89 毫米。右例此时传入驱动为负，完整指令与位姿逐拍相同。共 18 条足式仿真，覆盖一个运动日程及其镜像，实验干预限定于预设时段。[通行增量的计算](object_motion.py#L404) · [有符号运动读出](fly_navigation.py#L706) · [几何、事前预测及全部分支](evidence/v37_mechanism_10.json)

### 停车余量与折返时的让行写入

第 09 轮固定发布主干。负停车余量在横穿选择中扣分，正的快速通过迟到证据按既有增益累加。即使清除负停车扣分，当拍置信度上限仍为 0.185。两个斜向镜像从同一状态改动三拍，单去扣分或单增时序证据均仍接触，合用后均安全通过。原始纵向撤回系数为零，v37 学到的前进读出仍可从共同让行信号形成纵向抑制。只增强这条有效纵向通路，两例均通过；只增强转向作用，两例仍接触。四个一般折返、短折返及直行对照的整程指令与位姿保持相同。[证据写入](crossing_choice.py#L48) · [有效纵向读出](passage_recovery.py#L56) · [纵向与转向作用位置](object_motion.py#L349)

四个新分叉在运行前均预测会明显压低前进，实际首拍下降 0.463–0.955 米/秒。改变斜向几何的两个镜像通过，改变时序和种子的两个镜像仍接触。同样三拍改为从首次可见折返开始，右例通过，左例仍在缓慢后退时发生左前足端接触（第 10 轮按碰撞几何复核）。主实验 30 条新整程与 6 条旧原版参照，失败追问另加 6 条新整程。干预限于已观察到的同对象相遇，结论仅覆盖这些足式仿真前缀。[预设预测、逐条件数据、写入时机与剩余失败](evidence/v37_mechanism_09.json)

### 解除让行与再次减速

逐对象让行活动比较当前触发与衰减历史，再按相遇几何决定保留多少。它调节的是横穿通路额外产生的前进和转向响应。折返案例的首次持续前进时，该对象的额外前进活动为零，单独清空或置满让行活动都得到 +0.320 米/秒。对象折返后，同状态下这两项干预分别得到 +0.705 与 −0.126 米/秒。[让行活动的更新](crossing_choice.py#L67) · [额外前进响应的读出](object_motion.py#L316) · [发布版纵向调节](passage_recovery.py#L56)

四个新布局及镜像中，七个前缀达到了预定的让行条件；第八个原版在产生合格前缀前发生接触。七个前缀上的原版、普通指数滤波、停止补充新证据、旧活动仅按时间衰减分别安全通过 6、5、3、6 个。普通滤波沿用同一触发与几何保持信号，只用五条旧轨迹标定，在七个前缀上复现首次持续前进时间，差值不超过 0.1 秒。停止补充新证据造成两次实际接触。中途停留案例只切断早期补充已足以复现提前启动和接触；折返案例的首次启动时间保持一致，第二次相遇的动作出现分化。更改障碍离开时刻，提前启动也可以安全完成。主批 28 条、追加 8 条闭环，继续冻结发布权重。[事前预测、全部失败和同状态干预](evidence/v37_mechanism_07.json)
