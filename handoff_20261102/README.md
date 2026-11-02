# 当前：五种子复现与机制实验已完成（2026-11-02）

[科研判断](research/dna_steering/results/coordination_replication_20261102_01/confirmation/interpretation.md) · [实际表图](research/dna_steering/results/coordination_replication_20261102_01/confirmation/result.md) · [执行交接](research/dna_steering/replication_handoff.md) · [四足判断](research/dna_steering/quadruped_transfer.md)。十方法×五独立初始化/采样种子，50拟合各720更新，36000逐拟合更新/7200批量优化调用。主测试552配对场景、108基础物理情境、27600回合；另8世界1600查询/800闭环，急性干预1080回合。三项必要实现检查分别通过，旧结果/权重/失败保留，新测试已打开不再调参。

匹配旧每腿执行器分布时roles89.7%、最差80%，普通有状态C/A85%；全腿统一tau=.085高需求时roles61.3%、种子范围11.7–100%，generic28%、C/A48.7%。角色坐标相对同参数网络的主要99%区间含零，未建立稳定独特优势。记忆/反馈有条件性作用，但故障期间roles23.75%对重训去局部反馈22.92%，接触特异补偿未确认。完整状态功能前馈有开发学习效率信号，不能替代主泛化结果；容差变化影响排名。

主张收缩为功能坐标与一般状态反馈/记忆的条件性价值。仅建议有上限的四足仿真原则验证，暂缓直接权重迁移/实机投入，不以Bio排名第一为目标。当前无四足/三维/完整MPC结果。代码与文档见replication模块及对应实现/原理；completion.json记录当前完成状态。以下为历史记录。
# 当前：五种子复现与机制实验执行中（2026-11-02）

用户新授权保持架构并扩大独立复现。[执行前协议](research/dna_steering/replication_protocol.md)，新批次results/coordination_replication_20261102_01；训练/开发与旧已开测试完全分开。五独立初始化和采样种子，十方法包含功能坐标/去符号、纯前馈/等参数功能前馈、完整当前状态人工前馈、去局部反馈、局部/集中C/A。计划50拟合，当前仍在训练，不把计划数当完成结果。

两项批量训练/力学一致性检查和一项完整状态前馈属性检查已通过；8个新慢执行器高需求可达性样本已找到可行轨迹。720更新与必要的960扩展、全新配对速度×伺服测试和持续接触故障按协议执行。测试尚未生成，历史结果保留。以下为历史状态。
# 当前：协调第一阶段已完成（2026-11-02）

[实际结果与图](research/dna_steering/results/coordination_stage1_20261102_01/confirmation/result.md) · [科研判断](research/dna_steering/results/coordination_stage1_20261102_01/confirmation/interpretation.md) · [执行交接](research/dna_steering/coordination_handoff.md)。公共B=.03m，独立方向/速度/事件时序，统一新开发归一化目标；可达性15样本全部通过，八网络各480/两分配器各240，共4320正式更新，225独立测试世界/2250回合，另8世界160需求干预回合。独立coordination_core/run/analysis/sensitivity与对应实现/原理文档已交付，三个针对性检查分别通过。

原语可形成有效速度分化，普通C/A也能完成联合任务。慢伺服联合通过roles100%/同169参数generic83.3%/局部C/A78.9%；组合98.9%/92.2%/83.3%，但相对generic的组合增益区间含零。主要增量是高速度需求覆盖和误差尾部，平均速度误差近同；ID人工速度精度更好，容差改变会影响排名。主张收缩为生理来源功能坐标先验的条件性鲁棒性，不称独有表达/全面优势。

新测试已打开，不继续本批调参。近似标称接触分配表现弱，不代表强经典控制；完整MPC、五种子、重训结构消融和三维迁移未执行。下一阶段仅建议固定高需求×慢执行器现象的多种子复现，不增加神经元。模型无三维平衡/实机验证；以下均为历史状态。
# 当前：神经运动原语v2.2，架构与初测已完成

2026-11-02交接；训练与确认批次2026-11-01。已从PID残差改为六腿S缩步/P扩步直接控制，基础幅度为任务无关常量。[研究设计](research/dna_steering/recruitment_design.md) · [最新结果与图](research/dna_steering/results/primitive_v22_20261101_01/confirmation/result.md) · [科研解释](research/dna_steering/results/primitive_v22_20261101_01/confirmation/interpretation.md) · [后续实验](research/dna_steering/recruitment_experiments.md) · [执行交接](research/dna_steering/recruitment_handoff.md)。

本轮新数据6模型/360更新、64独立测试世界/768回合，另8世界96需求诊断回合。170参数roles_only方向MAE ID/OOD .25873/.28317，同170参数generic_roles .55666/.57242；218参数共同驱动no_filter .23994/.26286更精确。功能坐标有短预算学习信号，但速度需求尚未造成有效原语重分配，不能宣称生物动态招募优势成立。机械功代理/速度精度存在折中，模型无三维平衡或实机验证。

代码、模型、训练曲线、所有失败及六项必要检查结果已交付；QP/MPC、同动作域C/A参考、充分预算/多种子及三维迁移尚为后续设计。旧v2.1与Phase1–3保留，不在已开测试调参。以下内容为历史状态。
# 当前主线：DNa01/DNa02 双时间尺度转向

2026-10-31 后续小阶段已完成：[结构归约＋20动物真实数据初步验证](research/dna_steering/results/structure_physiology_20261031_01/result.md)。普通双极点能复现去竞争后的工程控制；形状约束模型在动物留出预测中弱于通用模型（NMSE .9653 对 .9094，差值区间 [.0141,.1031]），未增加当前Bio独特优势的证据。原论文生理核尚未可靠复现，异常全部保留。建议收束当前性能优越性路线；本轮不追加训练或重开测试。[代码与复现](research/dna_steering/structure_physiology.md)。以下为历史。

2026-10-31 Phase 3 已完成：[实际机制消融与独立确认](research/dna_steering/results/phase03_20261031_01/confirmation/result.md)。144 新世界/6048 回合，支持快支路的精度作用和慢支路对本架构持续控制的必要性；竞争不可替代性及完整 Bio 优于强经典控制均未获支持。全部权重、失败、配对统计与复现命令见 [工程入口](research/dna_steering/README.md)。测试已打开，未继续调参。以下为历史状态。

2026-10-30 用户将主线切换至独立 [research/dna_steering](research/dna_steering/README.md)，本轮范围 Phase 0–1。统一转向动力学、PID/人工双时间常数/Bio 与三类闭环任务已实现；实际输出、参数和复现命令见新目录。旧 FlyNav 代码、模型和历史结果保留，以下状态为历史。

# FlyNav v0.3：动态课程DAgger正式完成

36模型/73728更新与独立闭环已完成，当前课程NO-GO。Bio课程−混合到达−3.5个百分点，Small Static到达55.6%但碰撞43.5%，尚不可靠。[正式主线](docs/current_mainline.md) · [完整报告](results/flynav_v03_dynamic_dagger_20261030_02/report.md)。以下保留执行过程及旧实验入口。

# FlyNav v0.3：动态避障课程DAgger执行中

见[当前主线](docs/current_mainline.md)、[冻结前协议](research/flynav_v03/dynamic_protocol.md)。教师闸门先于学生，所有计划数与实测结果分开；历史DAgger/Recovery负结果保留。

# FlyNav v0.3：Recovery Replay A正式完成

[完整报告](results/flynav_v03_recovery_A_20261030_02/report.md) · [研究判断](results/flynav_v03_recovery_A_20261030_02/interpretation.md) · [唯一主线](docs/current_mainline.md)

18次同期重训、120新世界、180独立同起点库、五类OOD已执行。当前采样配方NO-GO：Bio主到达差−3.6个百分点[−8.6,+1.7]、碰撞+5.8[+0.3,+11.7]；同起点到达也下降。B预设条件不触发；保留Standard，下一步先做训练侧标签/可干预性诊断。以下为历史结果。

# FlyNav v0.3：DAgger正式完成（2026-10-30）

[完整报告](results/flynav_v03_dagger_20261029_01/report.md) · [研究判断](results/flynav_v03_dagger_20261029_01/interpretation.md) · [唯一主线](docs/current_mainline.md)

4轮×3种子训练和60新世界/五类OOD已执行。Bio到达28.9%、碰撞50.0%；相对同预算BC-extra到达+22.8个百分点[15.0,31.7]，碰撞差−3.3[−11.1,3.9]。Small35.0%到达/39.4%碰撞更好，真实LC4额外价值及可靠避障未成立。下一项优先恢复监督覆盖；多巴胺分支冻结。以下为历史入口与状态。

# FlyNav v0.3 正式实验结果（2026-10-29）

[总报告](../../FLYNAV_V03_EXPERIMENT_REPORT_20261029.md) · [新留出闭环/Parent比较](results/flynav_v03_control_balance_20261029_01/report.md) · [多巴胺与原BC](results/flynav_v03_dopamine_20261029_01/report.md)

已完成实际风险训练、三种子闭环、强基线、局部塑性控制及启动续训。风险AP=.9461；新场景Bio到达13.3%、碰撞48.9%，多巴胺未超冻结，不支持真实先验的额外价值或可靠部署。下一项为DAgger/状态覆盖。以下为历史入口与进度。

## FlyNav v0.3 当前交付（2026-10-29）

[Sol High 执行交接](research/flynav_v03/sol_high_handoff.md) · [多巴胺研究决策](research/flynav_v03/dopamine_research_decision.md) · [训练设计](research/flynav_v03/dopamine_training_design.md)。核心网络、非梯度局部学习及二维闭环已实现并做小规模冒烟；正式效果比较尚未执行。本轮按用户分工交付代码与研究决策，不以冒烟成绩宣称先验/多巴胺优势。

# MaleCNS：FlyNav v0.3

**唯一活跃研究主线（2026-10-29）：可训练连接组启发视觉—运动网络。**

[正式主线](docs/current_mainline.md) · [运行入口](research/flynav_v03/README.md) · [架构](research/flynav_v03/architecture.md) · [协议](research/flynav_v03/protocol.md)

本轮推进风险训练、强基线、行为克隆和二维闭环。以下内容为历史记录，旧任务范围不覆盖本轮授权。

## 历史入口与结果（非活跃）

# MaleCNS FusionNav

本目录是唯一维护的工程主线。当前研究不再按旧导航实验顺序推进。

最新完成：**LPLC2-inspired v0.2**。[设计](research/flynav_v01/v02_design.md)、[协议](research/flynav_v01/v02_protocol.md)、[正式报告](results/flynav_lplc2_v02_20261029_01/report.md)。700个独立基础组、1400条视频，3种子、18模型/消融、3种有效性视图及旧测试参考均完成。主视图AP：L0=.7884、L1=.8099、L2=.8489、LC4+L2=.8793、MOMENT+L2=.9009、人工空间模型=.9467。L2整体优于L0，但反向抑制/分支整合独立收益尚未明确；未发现难以被简单人工模型替代的机制。单序列预警及低纹理/噪声仍受限，暂不建议直接进入机制验证闭环。以下“最新”为上一轮历史记录。

最新：按用户“本轮只进行动态碰撞测试”的范围，FlyNav已完成[固定物理仿真协议](research/flynav_v01/collision_protocol.md)的一批320条视频、128条独立测试，见[报告](results/flynav_collision_20261029_01/report.md)。BIO AP=.8514，MOMENT=.8757，MASK-only=.9333；未证明真实权重或更低复杂度优势，缺失模式的预测性是重要归因限制。6项新增测试通过，正式批仅运行一次。未启动真实LPLC2机制实验或机器人闭环。

2026-10-29：当前推进[FlyNav LC4+LPLC2双通路设计](research/flynav_v01/README.md)。特征级核心、强基线接口及分支消融已实现，10项测试通过；[合成诊断](results/flynav_dual_path_core_20261029_01/report.md)保留半侧可见平移假阳性。Future work检验真实连接机制的人工模型替代边界及机器人行为价值。以下为历史静态研究结论。

2026-10-28 用户已将研究转向 **LC4 空间组织到方向性动作**。A1/A2 及一次固定 B 已完整执行：126 个 LC4 输入和独立定向格点 q 已建立，H1/H2 获限定支持；BIO 主要 MAE 0.1507，差于普通空间矩 0.1141 和平滑梯度 0.1217，不支持真实权重细节优势或推进 BIO 闭环。见[正式报告](results/spatial_visuomotor_20261028_02/report.md)及[执行记录](results/spatial_visuomotor_20261028_02/execution.md)。早期未就绪记录保留，不继续 LPLC1 或完整图训练。

## 研究文档

- [FlyNav双通路实现与设计](research/flynav_v01/README.md)、[执行计划](docs/flynav_v01_execution_plan.md)和[首次设计对齐](docs/flynav_v01_design_review.md)：已完成特征核心、共同图像及有限独立碰撞测试；闭环未启动。

- [新主线研究入口](research/spatial_visuomotor_20261028/README.md)
- [第一批实验方案](research/spatial_visuomotor_20261028/experiment_plan.md)与[Sol High 交接任务](research/spatial_visuomotor_20261028/sol_high_handoff.md)
- [可学习拓扑与感知损伤后少样本适应](docs/learnable_adaptation_protocol.md)及[完整运行报告](results/learnable_adaptation_20261028_01/report.md)：36配置、72次20轮候选训练、216次适应全部完成；未发现原图独有学习/适应优势，GRU/LSTM绝对性能更高。
- [当前唯一主线](docs/current_mainline.md)
- [沿用的方法原则：能力与独立贡献](docs/independent_function_reorientation.md)
- [已完成：独立计算能力面板 V1](docs/malecns_independent_capacity_v1.md)
- [V1结果与诊断](results/malecns_history_v1/capacity_v1_20261027_01/interpretation.md)
- [V1 文献与本地依据](docs/capacity_v1_literature.md)
- [已完成：结构先行与 PFN→hDeltaB 小试](docs/structure_first_experiment_plan.md)
- [PFL3 功能发现方案](docs/pfl3_function_discovery_plan.md)
- [已停止的 Same/Different 设计](docs/same_different_discovery_plan.md)
- [冻结与停止路线](docs/frozen_routes.md)
- [文档索引与运行参考](docs/project_overview.md)

当前优先研究 LC4 空间对应与方向读出，继续沿用[能力、贡献与结构优势分开评估的原则](docs/independent_function_reorientation.md)。指定群体在固定 LIF 下发放、离线分类器可解码，都不能替代独立任务表现。以下保留既往能力实验结论。

能力面板V1及用户补充已完成2,768条网络记录。固定rate参数，两类输入分别校准均为54，DNp01保留主终点：空间传递三条件均100%；T2完整网络超过直达通路但低于普通250 ms滤波；冲突融合和报警没有胜过相称强基线。64维阴性状态探针仅作解释，未替换主成绩。见[报告](results/malecns_history_v1/capacity_v1_20261027_01/report.md)。

共同末项 AAX/ABX/BAX/BBX 筛查也已完成：384 条新历史、20 个固定读出。O 与 W1 接近，W2/W3 较弱，尚未建立稳定结构优势；见[结果](results/malecns_history_v1/same_different_20261027_01/report.md)。本批正式停止。

PFNd/PFNv→hDeltaB 的[结构准备](results/malecns_history_v1/structure_design_20261027_01/report.md)及 64 条小试已完成。PFN 被激活，下游无脉冲；DeltaK=0、0/4 通过，见[结果](results/malecns_history_v1/pfn_alignment_20261027_01/report.md)与[解释](results/malecns_history_v1/pfn_alignment_20261027_01/interpretation.md)。该局部阴性保留，其停止条件不再作为整个项目的能力评估门槛。

## 运行入口

```bash
./bootstrap.sh
./start.sh --config profiles/service_neural_shadow.json --log-dir logs/shadow_001
```

ROS 2 Jazzy / Gazebo Harmonic 的环境信息见 [WSL 环境记录](docs/wsl_jazzy_environment.md)。既有 Gazebo 手动操作见[可视化实验说明](docs/手动可视化实验.md)；该流程属于工程基线，不是当前研究主线。

默认服务为 shadow；没有实车控制出口。保留的原地图资源尚未接入当前评测入口，旧工程结果不等于本副本重新验收。
