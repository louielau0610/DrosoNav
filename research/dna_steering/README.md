# 当前：训练稳定性、功能先验与平面四足验证完成（2026-11-02）

最新[完整科研报告](results/coordination_stability_20261102_01/confirmation/interpretation.md)、[实际比较表](results/coordination_stability_20261102_01/confirmation/result.md)、[四足独立判断](results/quadruped_principle_20261102_01/confirmation/interpretation.md)、[执行交接](stability_handoff.md)。五新种子601–605，六足13组各960更新，四足四组各360，共85拟合/69600完成预算更新；主确认合计192基础情境、864配对场景、129600累计预算回合，另1280需求查询、640需求闭环和1440急性回合。两项新增必要检查通过，历史实验未重跑。

同一新批原架构名义/困难覆盖训练在.18m/s、tau=.085时通过64.6%/100%，最差速度MAE .04561/.02160；主速度改善.01258m/s、98.75%区间[.00357,.02080]。完整当前状态功能/普通坐标FF和递归的主要误差增量也获支持；学习到达平均216/528、168/396更新。原压缩观测组没有普遍坐标优势，普通C/A很强，接触特异优势未建立。tau=.11时原覆盖网络最差种子仍16.7%，完整状态功能递归与C/A则五种子均100%。

可变腿数接口与从头训练的平面四足POC已完成；四足慢条件原网络94.2%、C/A100%，更慢条件仍明显退化。支持功能先验与一般状态/历史控制的后续三维验证，不支持直接权重迁移、Go2实机或独有招募机制主张。原720及扩展960预算均保留；两套独立测试已经打开，后续调参必须用新批次。以下均为历史状态。

# 历史：五种子复现与机制实验已完成（2026-11-02）

[科研判断](results/coordination_replication_20261102_01/confirmation/interpretation.md) · [实际表图](results/coordination_replication_20261102_01/confirmation/result.md) · [执行交接](replication_handoff.md) · [四足判断](quadruped_transfer.md)。十方法×五独立初始化/采样种子，50拟合各720更新，36000逐拟合更新/7200批量优化调用。主测试552配对场景、108基础物理情境、27600回合；另8世界1600查询/800闭环，急性干预1080回合。三项必要实现检查分别通过，旧结果/权重/失败保留，新测试已打开不再调参。

匹配旧每腿执行器分布时roles89.7%、最差80%，普通有状态C/A85%；全腿统一tau=.085高需求时roles61.3%、种子范围11.7–100%，generic28%、C/A48.7%。角色坐标相对同参数网络的主要99%区间含零，未建立稳定独特优势。记忆/反馈有条件性作用，但故障期间roles23.75%对重训去局部反馈22.92%，接触特异补偿未确认。完整状态功能前馈有开发学习效率信号，不能替代主泛化结果；容差变化影响排名。

主张收缩为功能坐标与一般状态反馈/记忆的条件性价值。仅建议有上限的四足仿真原则验证，暂缓直接权重迁移/实机投入，不以Bio排名第一为目标。当前无四足/三维/完整MPC结果。代码与文档见replication模块及对应实现/原理；completion.json记录当前完成状态。以下为历史记录。
# 当前：五种子复现与机制实验执行中（2026-11-02）

用户新授权保持架构并扩大独立复现。[执行前协议](replication_protocol.md)，新批次results/coordination_replication_20261102_01；训练/开发与旧已开测试完全分开。五独立初始化和采样种子，十方法包含功能坐标/去符号、纯前馈/等参数功能前馈、完整当前状态人工前馈、去局部反馈、局部/集中C/A。计划50拟合，当前仍在训练，不把计划数当完成结果。

两项批量训练/力学一致性检查和一项完整状态前馈属性检查已通过；8个新慢执行器高需求可达性样本已找到可行轨迹。720更新与必要的960扩展、全新配对速度×伺服测试和持续接触故障按协议执行。测试尚未生成，历史结果保留。以下为历史状态。
# 当前：协调第一阶段已完成（2026-11-02）

[实际结果与图](results/coordination_stage1_20261102_01/confirmation/result.md) · [科研判断](results/coordination_stage1_20261102_01/confirmation/interpretation.md) · [执行交接](coordination_handoff.md)。公共B=.03m，独立方向/速度/事件时序，统一新开发归一化目标；可达性15样本全部通过，八网络各480/两分配器各240，共4320正式更新，225独立测试世界/2250回合，另8世界160需求干预回合。独立coordination_core/run/analysis/sensitivity与对应实现/原理文档已交付，三个针对性检查分别通过。

原语可形成有效速度分化，普通C/A也能完成联合任务。慢伺服联合通过roles100%/同169参数generic83.3%/局部C/A78.9%；组合98.9%/92.2%/83.3%，但相对generic的组合增益区间含零。主要增量是高速度需求覆盖和误差尾部，平均速度误差近同；ID人工速度精度更好，容差改变会影响排名。主张收缩为生理来源功能坐标先验的条件性鲁棒性，不称独有表达/全面优势。

新测试已打开，不继续本批调参。近似标称接触分配表现弱，不代表强经典控制；完整MPC、五种子、重训结构消融和三维迁移未执行。下一阶段仅建议固定高需求×慢执行器现象的多种子复现，不增加神经元。模型无三维平衡/实机验证；以下均为历史状态。
# 当前：神经运动原语v2.2，架构与初测已完成

2026-11-02交接；训练与确认批次2026-11-01。已从PID残差改为六腿S缩步/P扩步直接控制，基础幅度为任务无关常量。[研究设计](recruitment_design.md) · [最新结果与图](results/primitive_v22_20261101_01/confirmation/result.md) · [科研解释](results/primitive_v22_20261101_01/confirmation/interpretation.md) · [后续实验](recruitment_experiments.md) · [执行交接](recruitment_handoff.md)。

本轮新数据6模型/360更新、64独立测试世界/768回合，另8世界96需求诊断回合。170参数roles_only方向MAE ID/OOD .25873/.28317，同170参数generic_roles .55666/.57242；218参数共同驱动no_filter .23994/.26286更精确。功能坐标有短预算学习信号，但速度需求尚未造成有效原语重分配，不能宣称生物动态招募优势成立。机械功代理/速度精度存在折中，模型无三维平衡或实机验证。

代码、模型、训练曲线、所有失败及六项必要检查结果已交付；QP/MPC、同动作域C/A参考、充分预算/多种子及三维迁移尚为后续设计。旧v2.1与Phase1–3保留，不在已开测试调参。以下内容为历史状态。
# 当前：v2.1 神经运动原语架构与初步实训完成（2026-11-01）

已替换PID残差方案：学习的共同驱动与缩步/扩步群体直接生成六腿目标，经相位/接触影响身体运动。[新设计](recruitment_design.md) · [实际结果与图](results/primitive_v21_20261101_01/confirmation/result.md) · [科研判断](results/primitive_v21_20261101_01/confirmation/interpretation.md) · [后续交接](recruitment_handoff.md)。20模型/1200更新、64独立测试世界/1664回合；初始4项检查及补充1项检查通过。开发预选no_filter保留递归、去掉额外低通。有限预算下优于同模板通用网络的方向学习，但速度/工作有折中；局部反馈与全部通路不可替代性未建立。平面接触模型无三维平衡，不称实机或真实神经回路复现。历史v1文档保存在`*_v1.md`，历史控制器和试验不变。

# 历史：v1 状态依赖神经招募设计（已被v2替代）

v1当时只完成[设计](recruitment_design_v1.md)、代码及[交接](recruitment_handoff_v1.md)，没有训练；5项数值检查通过。其PID残差/双侧递归架构被本轮用户要求的架构重构取代。下列Phase 1–3历史成果与负结果继续保留。

# DNa01/DNa02 双时间尺度转向：Phase 0–3 与后续初步验证

**后续有界阶段完成，建议收束当前Bio性能优越性路线。** [实际结果与真实预测图](results/structure_physiology_20261031_01/result.md) · [代码/复现](structure_physiology.md)。普通双极点复现去竞争后的工程模型；20动物×120s原始记录、60次外层留出，形状约束/通用/静态平均NMSE .965335/.909363/.973901。约束减通用 +.055972，动物配对描述性95%区间 [.014141,.103112]，13/20动物更差；约束相对静态的区间含零。未超过校准均值基线的动物分别8/6/9只。没有追加有利配方。原作者谱核2/23在指定片段无输入变化而不可识别，其余有限值输出也未建立可靠复现；不能把本批当成真实DNa功能的否定。Phase3控制器与测试保留原样。以下为历史。

**Phase 3 已完成（2026-10-31）。** [一次性确认结果](results/phase03_20261031_01/confirmation/result.md) · [冻结策略与协议](results/phase03_20261031_01/frozen.json) · [全部配对统计](results/phase03_20261031_01/confirmation/paired_statistics.csv) · [执行/复现](phase3.md)。版本 `dna-steering-phase03-v1`。新独立基础世界 144 个、42 个冻结控制器实例、6048 条实际闭环。每结构同为 2739 次目标求值，包含完整 Bio、四消融及四经典基线；原参数直接消融和重新整定消融均保留。

在本架构及有限搜索范围内，重新整定去快导致 nIAE 增加 8.8%（调整后 98.75% Δ区间 [0.003095,0.008841] rad），支持独立精度贡献；但去快失败 2/144、完整 Bio 3/144，不能称快通路对稳定控制绝对必要。去慢后误差增加 283.7%、失败 66/144，支持慢通路对本架构持续控制的必要性。去竞争误差增加 0.5%、快慢交换增加 2.5%，调整后区间均包含零，未支持其重新优化后的不可替代性。交换在冻结参数下明显有害、重新整定后基本恢复，展示“参数依赖”与“结构必要性”的区别。

完整 Bio nIAE=0.068804 rad，开发预选 PID=0.068037；Δ区间 [-0.003342,0.005458]，失败 3/144 对 2/144。**未支持完整 Bio 在未见场景稳定优于公平整定经典控制器。** Bio 的三次失败均是未收敛伴持续振荡，发生于低阻尼、较高执行增益和 4 步延迟的阶跃世界；已保留 [失败与最差轨迹](results/phase03_20261031_01/confirmation/plots/step_worst.png)。

GRU 一个固定修复配方、3 种子各 100 次更新已跑完。修复终点开发失败分别 7/48、7/48、9/48，未全面解决稳定性；最优 GRU 仍由开发规则选回 Phase 2 正常种子。两种失稳种子保留修复后的较好检查点作辅助记录，全部原始和修复权重均保留。测试后没有调整参数、重选控制器或重开测试。16 项核心检查通过，配对统计以基础世界为重采样单位；报告含所有所需指标、未收敛时间截断和真实失败。

以下为 Phase 0–2 历史结果与入口。

独立工程，旧 FlyNav 代码、模型与结果保留。入口为当前目录；Phase 1 结果见 [results/phase01_20261030_02/result.md](results/phase01_20261030_02/result.md)，Phase 2 正式结果见 [results/phase02_20261031_07/result.md](results/phase02_20261031_07/result.md)。代码版本 `dna-steering-phase02-v1`，每次运行保存源码副本，历史输出不覆盖。

本轮完成统一仿真、三类任务、Phase 1 整定 PID/人工双时间常数/Bio，以及 Phase 2 的同预算 Bio/MLP/GRU 训练与 lead-lag/LQR 强基线。全部是明确设计的工程仿真实验。尚未开展 Phase 3 的消融、独立测试、配对区间与样本效率。当前不能声称 Bio 优越或 MaleCNS 连接价值。

Phase 0–1 已退出：三篇一手文献核对、官方身份表及失败查询均有产物；48 世界×3 方法的闭环已完成，最终参数已保存。Phase 2 使用独立训练世界（seed=5100），开发验证仍为 Phase 1 的 seed=4100；最终测试未生成、未打开。三种可训练模型共享同一观测、同一损失和同一 Adam/BPTT 预算；Bio 使用功能性结构先验初始化，不使用 Phase 1 开发集拟合值。经典基线只在训练世界整定。

| 方法 | 全开发 nIAE rad | 扰动 nIAE rad | 阶跃平均超调 rad | 阶跃稳定时间 s | 最终阈值失败 |
|---|---:|---:|---:|---:|---:|
| PID | 0.062968 | 0.018679 | 0.169961 | 1.9100 | 0/48 |
| 人工双时间常数 | 0.064030 | 0.022802 | 0.252394 | 1.7688 | 0/48 |
| Bio | 0.059018 | 0.021079 | 0.111031 | 1.2975 | 0/48 |

Bio 开发误差较低，但扰动误差高于 PID；人工基线亦均能运行。不能从一次开发整定宣称整体优越，尤其 Bio 搜索次数更多。Bio 最优参数靠近若干搜索边界，竞争系数约 0.133；人工双时间常数最优慢支路增益约 0.213，明显小于快支路 9.403。当前数据不能证明慢支路/竞争不可替代。每方法最差候选重放分别触发 PID 36/48、人工 33/48、Bio 38/48 失败；这些是搜索失败，不是最终策略失败。

## Phase 2：同预算训练与强人工基线

训练世界使用 `scenarios(seed=5100)`，与开发验证 `seed=4100` 分离；最终测试未生成。三种可训练控制器共享 5 维观测、同一目标 `mean|e| + .01 mean(u²) + .001 mean((du/dt)²) + .1 mean(阶跃超调)`、同一 Adam 和同一 BPTT 预算：25 epoch，每 epoch 4 个固定 12 世界小批（共 48 世界×600 步，100 次更新），模型种子 20261031/20261032/20261033。MLP 为 5→16→16→1（385 参数），GRU 为 16 单元（1121 参数），Bio 保留 6 个结构参数且从功能性结构先验 `DEFAULT_BIO` 初始化；Phase 1 在开发集整定的 Bio 参数只作参考，不用于 Phase 2 热启动。

Phase 2 开发集（48 世界，最终测试未打开）的主结果：

| 控制器 | 参数量 | 开发 nIAE (rad) | 种子间 SD | 动作 TV | 失败/世界 |
|---|---:|---:|---:|---:|---:|
| PID | 5 | 0.063069 | — | 22.317 | 0/48 |
| 人工双时间常数 | 5 | 0.064840 | — | 19.571 | 0/48 |
| lead-lag | 4 | 0.067411 | — | 23.449 | 0/48 |
| LQR（标称模型） | 4 | 0.068955 | — | 29.679 | 0/48 |
| Phase 1 Bio（开发集整定，参考） | 6 | 0.059018 | — | 21.239 | 0/48 |
| Bio（同预算梯度训练） | 6 | 0.071159 | 0.000000 | 15.721 | 0/48 |
| MLP（3 seeds） | 385 | 0.078165 | 0.010242 | 13.903 | 2/144 |
| GRU（3 seeds） | 1121 | 0.663220 | 0.744425 | 9.444 | 90/144 |

同预算下 Bio 的 3 个种子结果相同（全批量确定性训练），nIAE 0.0712、0 失败；MLP 三种子约 0.071/0.090/0.073，其中 1 个种子在扰动族触发 2 个世界失败；GRU 仅种子 20261031 正常（0.0800、0 失败），另两个种子分别 1.5017（48/48 失败）与 0.4080（42/48 失败），表现为 BPTT 训练不稳定。PID 仍优于同预算 Bio，且 Phase 1 Bio 的 0.0590 是开发集整定值，不能作为泛化或公平对照。因此本阶段**不声称 Bio 优于经典控制或 MLP**，也不声称机制或连接组优势；GRU 的不稳定需在 Phase 3 前修正训练协议或单独报告。

冻结权重的 replay 已验证：`replay_20261031_01` 与正式运行的 672 行开发指标逐值相同（nIAE、稳态误差、动作 TV/RMS、饱和占比、失败标志最大差 0.0），抽检 4 个控制器全部轨迹数组最大差 0.0，见 [verification.json](results/phase02_replay_20261031_01/verification.json)。结果、权重、训练曲线、逐场景指标与图见 [正式运行](results/phase02_20261031_07/result.md) 和 [replay](results/phase02_replay_20261031_01/result.md)。

PID、人工双时间常数、lead-lag 与 nominal-model LQR 只在训练世界用 differential_evolution 整定（18 代、每维 8 成员），随后冻结。LQR 使用标称 J=0.24、b=1.0、k=1.0，不读取真实隐藏参数、扰动或延迟；它是模型式参照，不是同等信息对照。Phase 2 主结果、配对差异、冻结权重、训练曲线和评估耗时见 [正式运行](results/phase02_20261031_07/result.md)；`phase02_20261031_01` 是经典整定批。run 02–06 为工程中止批（Bio 热启动泄漏、过阻尼先验、内存/算力受限），仅保留作记录，不用于结论。

## 运行

在 `C:\Users\86138\Desktop\MaleCNS\malecns_fusion_nav\malecns_fusion_nav` 执行，使用已验证的 Windows Python 3.12。包版本见本目录 requirements.txt；不要覆盖 FlyNav 的 WSL 虚拟环境。

```powershell
py -3.12 -m unittest research.dna_steering.test_core research.dna_steering.test_phase2 -v
py -3.12 -m research.dna_steering.run_phase1 --out research/dna_steering/results/my_new_run
py -3.12 -m research.dna_steering.run_phase1 --weights research/dna_steering/results/phase01_20261030_02/parameters.json --out research/dna_steering/results/my_replay
py -3.12 -m research.dna_steering.run_phase2 --out research/dna_steering/results/my_phase2 --epochs 25 --classical research/dna_steering/results/phase02_20261031_01/classical_parameters.json
py -3.12 -m research.dna_steering.run_phase2 --out research/dna_steering/results/my_phase2_replay --replay research/dna_steering/results/phase02_20261031_07
```

每个输出目录必须不存在。第二条重做有限开发整定；第三条只重放保存参数。所有场景、噪声、参数、随机种子都保存在运行目录；不读取旧 FlyNav 测试。Linux 下以 Python 3.12 和相同依赖运行同样模块命令，将 `py -3.12` 替换为 `python`。

身份与连接查询可独立重放（联网失败不影响仿真）：

```powershell
py -3.12 -m research.dna_steering.biology.extract_malecns --out research/dna_steering/biology/new_query
py -3.12 -m research.dna_steering.biology.map_annotations --annotations research/dna_steering/biology/body-annotations-male-cns-v1.0-minconf-0.5.feather --out research/dna_steering/biology/new_mapping
```

## 共用协议与模型

48 个开发世界，每类 16 个；每回合 12 s、dt=0.02 s。阶跃为 ±20/60/100/170°，初始绝对朝向随机；连续任务为四档频率的双正弦；扰动包含短脉冲、暂态偏置及增益/阻尼突变伴持续偏置。工程参数：J∈[0.18,0.30]，b∈[0.8,1.2]，k∈[0.85,1.15]，执行延迟 0–4 步，朝向噪声标准差 0.003 rad、角速度噪声 0.02 rad/s。场景 seed=4100，优化 seed=20261030。

`theta_next=wrap(theta+dt*omega)`；`omega_next=omega+dt*((k*u_delayed-b*omega)/J+disturbance)`。显式 Euler，命令先限幅 ±3，再限变化率 20/s，之后进入延迟队列。`v=0.2 m/s` 只积分二维轨迹作示意，不是避障或真实差速电机模型。单位为工程归一化输入，未校准果蝇或硬件。

所有控制器每步仅接收 `[sin(e),cos(e),omega_measured,previous_limited_command,v]`。方向约定为正角度沿数学正向旋转；Bio 中左右通道是符号标签，不据此推断生物解剖侧别。目标未来值、扰动、动力学参数、执行队列都不传给控制器。

PID 含滤波角速度微分反馈与 back-calculation 抗饱和（连同变化率限制）；人工双时间常数为两级并行低通误差加角速度阻尼；Bio 先将 `e-damping*omega` 输入短/长低通，快支路为两者差，慢支路为长低通，快增益约束高于慢增益。非负双侧驱动经交叉抑制后差分输出，没有人工 PID 后备或绕开两支路的误差旁路。时间常数范围见 controllers.py，均为设计超参数，未经生理曲线拟合。

有限搜索：SciPy differential_evolution，18 代、每维 8 个种群成员、不 polish，保留合理初始候选；PID/人工各 761 次目标求值，Bio 因 6 参数为 913 次。**Phase 1 不是同预算神经训练对比**，成本逐项记录；Phase 2 已另设同观测、同损失、同更新预算的 Bio/MLP/GRU 训练（见上节）。Phase 1 共同目标为 mean(|e|)+0.01 mean(u²)+0.001 mean((diff(u)/dt)²)。搜索和选型只使用上述开发集。

## 指标、失败与输出

主指标 `nIAE=Σ|wrap(target-theta)|dt/T`，单位 rad（按时长归一化，不除以 π）。日志每行状态为执行前 t，command/executed 为该步输出。上升时间仅适用于阶跃；超调按连续展开朝向投影测量，避免跨 ±π 误报。

固定角度容差 3°；稳定/恢复时间是事件后最后一次超限之后的首次进入，须剩余至少 0.5 s 且后续一直满足。未收敛输出空值，不用 0 代替。稳态误差取末 2 s；连续跟踪的该值为末窗跟踪误差。

失败阈值：角速度非有限或超过 20 rad/s；末 2 s 超出 ±3° 死区的误差符号切换至少 4 次；命令达到 99% 限幅且连续至少 2 s；阶跃/扰动到结束仍未稳定；连续任务 nIAE>0.35 rad。它们是预设工程筛查阈值，不是数学稳定性证明。另报动作总变差、RMS、饱和占比、上升/恢复时间及实际超调。

`trajectories/*.npz` 保存全部场景的状态、观测、命令/执行、快慢和左右活动；`scenarios.json` 保存完整外生量。`tuning_history.csv` 保存全部候选与目标，`tuning_cost.json` 保存真实开销。`rejected_candidate_*` 与对应图为各方法搜索中最差目标候选的真实失败重放，明确区别于最终选中策略，不能用来夸大最终失败率。

开发集不提供独立泛化结论。Phase 2 已用独立训练种子（5100）训练并在开发验证种子（4100）上报告；最终确认必须另设互不重叠的种子及动力学区间，此版本尚未生成。

## 证据与历史

[三篇一手文献与重合矩阵](literature_matrix.md) · [MaleCNS 身份/401 与别名问题](biology/connectome_mapping.md) · [实现索引](../../docs/modules/dna_steering_implementation.md) · [原理及边界](../../docs/modules/dna_steering_principles.md)。

`phase01_20261030_01` 为 v1 原始开发批。随后发现角度幅度与正负方向绑定，v2 将每种角度均覆盖两个方向，并补存拒绝候选失败轨迹；这是开发协议修正，旧批完整保留。没有打开最终测试或据其调参。工作目录无 Git 元数据，版本使用显式版本名与每批源码快照记录。
