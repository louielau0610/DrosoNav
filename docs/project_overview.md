# 当前：稳定性、功能先验与平面四足研究完成（2026-11-02）

入口[完整科研报告](../research/dna_steering/results/coordination_stability_20261102_01/confirmation/interpretation.md)、[协议](../research/dna_steering/stability_protocol.md)、[实现](modules/stability_implementation.md)、[原理](modules/stability_principles.md)、[执行交接](../research/dna_steering/stability_handoff.md)。新增stability模块负责可变腿数策略/对象、困难覆盖与嵌套数据、五种子独立训练、预算内择模、冻结后独立确认、机制/故障读出和图表；历史控制代码不改。

六足13组×五种子各960更新、四足四组×五种子各360，共85拟合/69600预算更新；两套主确认192独立基础情境、864配对场景、129600累计预算回合，另640需求闭环和1440急性回合。两项新语义检查通过。原架构困难覆盖将慢伺服通过由64.6%提高至五种子100%，连续误差与最差种子均改善；完整当前状态条件下坐标先验有独立学习/泛化增量，一般记忆同样有用，特殊接触招募未获支持。

接口(N,7)/(N,L,5)→(N,L)纵向足端目标，L=4/6，节律/几何/名义载荷由MorphologyPlant适配；完整状态功能递归及普通C/A都是下一步同等候选。实际四足POC仍为外部保持高度的平面模型，未做Go2/三维/实机/权重迁移。两套确认已打开，不再据其调参；旧模型、失败、源码、720及960状态均保留。

# 历史：五种子复现与机制实验已完成（2026-11-02）

[科研判断](../research/dna_steering/results/coordination_replication_20261102_01/confirmation/interpretation.md) · [实际表图](../research/dna_steering/results/coordination_replication_20261102_01/confirmation/result.md) · [执行交接](../research/dna_steering/replication_handoff.md) · [四足判断](../research/dna_steering/quadruped_transfer.md)。十方法×五独立初始化/采样种子，50拟合各720更新，36000逐拟合更新/7200批量优化调用。主测试552配对场景、108基础物理情境、27600回合；另8世界1600查询/800闭环，急性干预1080回合。三项必要实现检查分别通过，旧结果/权重/失败保留，新测试已打开不再调参。

匹配旧每腿执行器分布时roles89.7%、最差80%，普通有状态C/A85%；全腿统一tau=.085高需求时roles61.3%、种子范围11.7–100%，generic28%、C/A48.7%。角色坐标相对同参数网络的主要99%区间含零，未建立稳定独特优势。记忆/反馈有条件性作用，但故障期间roles23.75%对重训去局部反馈22.92%，接触特异补偿未确认。完整状态功能前馈有开发学习效率信号，不能替代主泛化结果；容差变化影响排名。

主张收缩为功能坐标与一般状态反馈/记忆的条件性价值。仅建议有上限的四足仿真原则验证，暂缓直接权重迁移/实机投入，不以Bio排名第一为目标。当前无四足/三维/完整MPC结果。代码与文档见replication模块及对应实现/原理；completion.json记录当前完成状态。以下为历史记录。
# 当前：五种子复现与机制实验执行中（2026-11-02）

用户新授权保持架构并扩大独立复现。[执行前协议](../research/dna_steering/replication_protocol.md)，新批次results/coordination_replication_20261102_01；训练/开发与旧已开测试完全分开。五独立初始化和采样种子，十方法包含功能坐标/去符号、纯前馈/等参数功能前馈、完整当前状态人工前馈、去局部反馈、局部/集中C/A。计划50拟合，当前仍在训练，不把计划数当完成结果。

两项批量训练/力学一致性检查和一项完整状态前馈属性检查已通过；8个新慢执行器高需求可达性样本已找到可行轨迹。720更新与必要的960扩展、全新配对速度×伺服测试和持续接触故障按协议执行。测试尚未生成，历史结果保留。以下为历史状态。
# 当前：协调第一阶段已完成（2026-11-02）

[实际结果与图](../research/dna_steering/results/coordination_stage1_20261102_01/confirmation/result.md) · [科研判断](../research/dna_steering/results/coordination_stage1_20261102_01/confirmation/interpretation.md) · [执行交接](../research/dna_steering/coordination_handoff.md)。公共B=.03m，独立方向/速度/事件时序，统一新开发归一化目标；可达性15样本全部通过，八网络各480/两分配器各240，共4320正式更新，225独立测试世界/2250回合，另8世界160需求干预回合。独立coordination_core/run/analysis/sensitivity与对应实现/原理文档已交付，三个针对性检查分别通过。

原语可形成有效速度分化，普通C/A也能完成联合任务。慢伺服联合通过roles100%/同169参数generic83.3%/局部C/A78.9%；组合98.9%/92.2%/83.3%，但相对generic的组合增益区间含零。主要增量是高速度需求覆盖和误差尾部，平均速度误差近同；ID人工速度精度更好，容差改变会影响排名。主张收缩为生理来源功能坐标先验的条件性鲁棒性，不称独有表达/全面优势。

新测试已打开，不继续本批调参。近似标称接触分配表现弱，不代表强经典控制；完整MPC、五种子、重训结构消融和三维迁移未执行。下一阶段仅建议固定高需求×慢执行器现象的多种子复现，不增加神经元。模型无三维平衡/实机验证；以下均为历史状态。
# 当前：神经运动原语v2.2，架构与初测已完成

2026-11-02交接；训练与确认批次2026-11-01。已从PID残差改为六腿S缩步/P扩步直接控制，基础幅度为任务无关常量。[研究设计](../research/dna_steering/recruitment_design.md) · [最新结果与图](../research/dna_steering/results/primitive_v22_20261101_01/confirmation/result.md) · [科研解释](../research/dna_steering/results/primitive_v22_20261101_01/confirmation/interpretation.md) · [后续实验](../research/dna_steering/recruitment_experiments.md) · [执行交接](../research/dna_steering/recruitment_handoff.md)。

本轮新数据6模型/360更新、64独立测试世界/768回合，另8世界96需求诊断回合。170参数roles_only方向MAE ID/OOD .25873/.28317，同170参数generic_roles .55666/.57242；218参数共同驱动no_filter .23994/.26286更精确。功能坐标有短预算学习信号，但速度需求尚未造成有效原语重分配，不能宣称生物动态招募优势成立。机械功代理/速度精度存在折中，模型无三维平衡或实机验证。

代码、模型、训练曲线、所有失败及六项必要检查结果已交付；QP/MPC、同动作域C/A参考、充分预算/多种子及三维迁移尚为后续设计。旧v2.1与Phase1–3保留，不在已开测试调参。以下内容为历史状态。
# 当前项目：神经运动原语v2.1（2026-11-01）

架构重构与初步实训已完成。[研究设计](../research/dna_steering/recruitment_design.md)、[结果](../research/dna_steering/results/primitive_v21_20261101_01/confirmation/result.md)、[结论边界](../research/dna_steering/results/primitive_v21_20261101_01/confirmation/interpretation.md)。模块`primitive_core`负责受约束平面六足接触/策略，`primitive_run`负责训练与确认，`primitive_compose`保存测试前消融修正与冻结，`primitive_analysis`生成只读图/动画。20模型1200更新、64测试世界1664回合；结果含积极学习信号与局部反馈/低通反证。

接口为(N,7)全局观测与(N,6,5)局部观测→(N,6)足端目标，无PID残差。详细[实现](modules/recruitment_implementation.md)、[原理](modules/recruitment_principles.md)、[执行](../research/dna_steering/recruitment_handoff.md)。原5维偏航接口及历史成果保留；该简化对象不验证三维稳定/实机可靠性。以下为历史。

# 历史项目：v1状态依赖招募设计

新增独立研究模块 `research/dna_steering/recruitment_*`：[研究依据与完整方案](../research/dna_steering/recruitment_design.md)、[Sol High交接](../research/dna_steering/recruitment_handoff.md)。数据流为六条件合成世界→原偏航对象/因果观测→招募/人工基线→开发冻结→独立确认→配对描述统计；后三阶段仅准备了代码，按用户要求尚未执行。5项数值检查通过，不是性能实验。[实现索引](modules/recruitment_implementation.md)与[原理](modules/recruitment_principles.md)记录具体模块及边界；后续变更须同步。原控制核心及历史数据保留。

# 历史项目：DNa01/DNa02 双时间尺度转向

结构归约/真实数据初步验证已完成，入口 [structure_physiology.md](../research/dna_steering/structure_physiology.md)，[结果](../research/dna_steering/results/structure_physiology_20261031_01/result.md)。新增 reduction（精确差分归约/384次旧开发闭环）、fetch_ephys/ephys_prefix（官方版本及MAT字节前缀提取）、physiology_pilot（20动物分组嵌套预测）、structure_summary（只读图/缺失估计与统计）。约束模型NMSE .9653，通用 .9094；配对区间支持本次约束误差更大，未支持独特计算优势。原谱核未可靠复现，所有数值失败和检测标记保留。6项针对性检查通过；原Phase3控制核心与冻结副本相同。本阶段收束，不自动扩大寻优；不能外推否定真实DNa功能或声称MaleCNS价值。以下为历史。

Phase 3 已完成：[一次性确认](../research/dna_steering/results/phase03_20261031_01/confirmation/result.md)。新增 phase3_models（消融与等预算搜索）、phase3_gru（有限修复）、run_phase3（开发/冻结/确认状态顺序）、phase3_report（基础世界配对推断与图）。144 新世界、6048 回合；支持快支路的精度收益与慢支路在本架构中的必要性，竞争/交换及完整 Bio 相对经典优越性均未获支持。最终测试已打开，参数及选择规则冻结。执行命令见 [phase3.md](../research/dna_steering/phase3.md)，16 项核心检查通过。以下为历史。

独立模块 [research/dna_steering](../research/dna_steering/README.md) 为当前主线，Phase 0–1。数据流：固定开发场景 → 带延迟/限幅转向对象 → 共用合法观测 → PID/人工双时间常数/Bio → 配对指标及轨迹。控制器不读取连接组文件，生物证据与工程参数分开保存。模块职责/函数索引见 [实现](modules/dna_steering_implementation.md)，约束与指标见 [原理](modules/dna_steering_principles.md)。

验证：`py -3.12 -m unittest research.dna_steering.test_core -v`；复现实验命令和实际结果见模块 README。所有新增结果均在该独立目录下，输出不可覆盖。模型或观测合同变化时同步模块文档及版本，最终测试不能用于调参。以下 FlyNav 状态仅作历史入口，旧代码与结果保持原样。

# 当前结果：FlyNav v0.3工程修复与训练完成

[最终报告](../results/flynav_v03_engineering_20261030_03/report.md)与[模型](../results/flynav_v03_engineering_20261030_03/models/)已交付。三种子/120新世界确认：Bio、Small到达均93.1%，碰撞3.1%/2.8%，超时3.9%/4.2%；1440真实回合、118901环境步。改进未以碰撞或长期停车增加换取。当前混合控制器已具备基础闭环能力，尚无真实LC4独特优势结论；详见[主线](current_mainline.md)。下面执行中描述为历史。

# 工程执行阶段（历史）

最终批次results/flynav_v03_engineering_20261030_03已完成Small/Bio三种子各1600更新。新开发60世界三种子：Bio90.0%到达/4.4%碰撞/5.6%超时；Small89.4%/1.7%/8.9%。当前进入冻结后的120新世界确认。代码入口[engineering.md](../research/flynav_v03/engineering.md)，实际运行与权重说明见[execution.md](../results/flynav_v03_engineering_20261030_03/execution.md)。这是视觉跟踪＋物理候选＋神经危险/进展评分的混合控制器，不宣称端到端学出了物理预测或真实LC4独特优势。下文为历史阶段。

# 独立科研诊断完成（历史）

[中文报告](../results/flynav_v03_diagnosis_20261030_01/report.md)、[全部检查点](../results/flynav_v03_diagnosis_20261030_01/checkpoint_appendix.md)、[离线分析与命令](../results/flynav_v03_diagnosis_20261030_01/execution.md)。新增分析产物仅在独立结果目录，正式模型/物理/前端/训练未改。确认有效运动感知、关键动作学习和验证选择是优先诊断点；尚不足以归因真实LC4独特价值。没有新增训练或测试世界。决策与后续条件见[主线](current_mainline.md)。

# 历史结果：FlyNav v0.3动态课程DAgger已完成

M0–M4完成；新增dynamic_world/run/evaluate/pipeline/report/tests及dynamic_next_steps。协议冻结后36模型实际训练，180新主世界/12运动关键世界，9060实际闭环；课程NO-GO，真实LC4额外优势未确立。[主线](current_mainline.md) · [结果](../results/flynav_v03_dynamic_dagger_20261030_02/report.md) · [判断](../results/flynav_v03_dynamic_dagger_20261030_02/interpretation.md)。旧结果只读保留，以下为历史过程。

# 当前活跃：动态避障课程DAgger

新增dynamic_world（连续动态物理/预测教师）、dynamic_run（闸门/预算匹配并集训练）、dynamic_evaluate（封存闭环/运动消融/资源）、dynamic_tests（5项接口与物理专项）。入口[当前主线](current_mainline.md)、[协议](../research/flynav_v03/dynamic_protocol.md)。旧实验代码/目录不改，图像与合法context为学生边界。

# 当前结果：FlyNav v0.3 Recovery Replay A已完成

[完整报告](../results/flynav_v03_recovery_A_20261030_02/report.md) · [研究判断](../results/flynav_v03_recovery_A_20261030_02/interpretation.md) · [正式主线](current_mainline.md) · [新协议](../research/flynav_v03/recovery_protocol.md)。新增recovery_data（历史状态/身份/标签索引）、recovery_train（同期有界采样重训）、recovery_world/evaluate（完整视觉历史快照与封存评测）、recovery_report（场景配对统计）。恢复元数据不进入学生KEYS，历史实验目录只读。

# 当前结果：FlyNav v0.3 DAgger已完成

[完整报告](../results/flynav_v03_dagger_20261029_01/report.md) · [研究判断](../results/flynav_v03_dagger_20261029_01/interpretation.md) · [唯一主线](current_mainline.md) · [采集/聚合/训练协议](../research/flynav_v03/dagger_protocol.md)。本批新增dagger_collect/train/run/evaluate/report；职责是学生访问状态监督、四策略共享数据池、同预算专家轨迹BC-extra、验证选型后封存测试与场景配对统计。代码索引和原则同步于research/flynav_v03，历史数据不覆盖，多巴胺保持冻结。

# FlyNav v0.3 正式执行更新

[当前唯一主线](current_mainline.md)及[总报告](../../../FLYNAV_V03_EXPERIMENT_REPORT_20261029.md)。风险、BC、多巴胺控制、OOD与新场景启动续训均已执行；质量仍不足，不能以停滞低碰撞当安全优势。

新增模块 formal.py（局部学习/重放编排）、parallel_evaluate.py（独立进程评价与时延）、balance.py（冻结视觉的启动平衡）、goal_only.py（事后贡献诊断）、report.py/balance_report.py（只读结果生成报告）。准确符号行号见[实现索引](../research/flynav_v03/implementation.md)，不变量见[原理](../research/flynav_v03/principles.md)。源、配置、权重、逐场景轨迹与推理时间分别保存，失败批和历史结果保持原样。

## v0.3 代码与研究分工更新

模块包括 `features.py`、`model.py`、`world.py`、`experiment.py`、`evaluate.py`，以及无反向传播的 `dopamine.py` / `dopamine_run.py`。职责/符号行号见[实现索引](../research/flynav_v03/implementation.md)，不变量见[原理](../research/flynav_v03/principles.md)，正式执行见[交接](../research/flynav_v03/sol_high_handoff.md)。核心与小规模冒烟已完成，大批由用户安排 Sol High 执行。旧成果和生产控制器保持原样。

# 项目概览：FlyNav v0.3

唯一活跃主线为 [FlyNav v0.3](current_mainline.md)，入口为 [research/flynav_v03](../research/flynav_v03/README.md)。数据流：单路图像 → 因果光流与有效性 → LC4 / 局部拮抗 / 人工对照 → 风险、方向、行动 → 二维仿真。

几何只用于渲染、教师、标签与评价；学生接收图像派生特征、目标指令和自身运动信息。禁止测试集选结构或以永久停车冒充成功。每批独立保存配置、源码、权重、预测、轨迹。实现与原理见 v0.3 模块文档。

## 历史索引（非活跃；原文保留）

# 文档索引

## 研究状态

- **最新完成：LPLC2-inspired v0.2完整实验**：[正式报告](../results/flynav_lplc2_v02_20261029_01/report.md)、[设计](../research/flynav_v01/v02_design.md)、[协议](../research/flynav_v01/v02_protocol.md)、[执行记录](../results/flynav_lplc2_v02_20261029_01/execution.md)。700组、1400视频、3训练种子、18模型/消融、3有效性视图及旧参考；8项新检查通过。L2整体优于L0，人工空间模型仍更强，未证明抑制不可替代；低纹理/噪声和整段预警误报阻碍直接闭环。代码实现与原理文档已同步。

- **最新完成：本轮仅动态碰撞测试**：[协议](../research/flynav_v01/collision_protocol.md)、[结果](../results/flynav_collision_20261029_01/report.md)、[执行记录](../results/flynav_collision_20261029_01/execution.md)。320条物理仿真视频，按场景组划分，128条独立测试；6项新增检查通过。BIO AP=.8514、MOMENT=.8757、MASK-only=.9333，未证明真实权重或复杂度优势。当前阶段结束，不自动启动机制实验或闭环。实现及原理已同步至FlyNav模块文档。

- **最新审计与外部参考**：[FlyNav 规划审计、FlyDrones/flybrain/DOOMFLY 核对与升级建议](flynav_audit_flydrones_20261029.md)。当前完成工程特征原型；下一项仍为独立物理任务协议。区分手工 MiniFly、真实连接组、工程读出与经过验证的行为，保留当前线性可替代性及部分可见失败证据。未修改代码或重复实验。

- **最新完成：共同视频输入与投影**：[设计及限制](../research/flynav_v01/shared_video_design.md)、[实现索引](../research/flynav_v01/implementation.md)、[诊断报告](../results/flynav_shared_video_20261029_01/report.md)。7项新增测试通过；8序列、24帧对、312特征。LC4与LPLC2使用同一图像推导的运动证据；q条带投影为未标定的工程代用。低纹理/变暗为未知，平移/旋转及缺失混淆均保留。下一阶段为独立物理任务协议；以下核心阶段结果保留。

- **当前推进：FlyNav双通路（2026-10-29）**：[设计与原型](../research/flynav_v01/README.md)、[实现](../research/flynav_v01/implementation.md)、[原理](../research/flynav_v01/principles.md)、[执行计划](flynav_v01_execution_plan.md)。已实现真实LC4结构读出与工程LPLC2径向拮抗、基线和消融；10项测试通过，6种合成运动诊断见[报告](../results/flynav_dual_path_core_20261029_01/report.md)。保留半侧可见平移假阳性。Future work以真实结构机制、明确人工模型替代比较及机器人行为收益为目标；尚无动态碰撞或闭环结论。首次[设计与现状对齐](flynav_v01_design_review.md)保留。下面“后续工作完成”指历史静态轮。

- **当前后续工作完成**：[LC4空间权重分解](../research/lc4_spatial_decomposition_round1/README.md)阶段0–4均PASS，见[正式报告](../results/lc4_spatial_decomposition_round1_20261028_02/stage4/report.md)、[配置](../results/lc4_spatial_decomposition_round1_20261028_02/stage2/config.json)、[实现](../research/lc4_spatial_decomposition_round1/implementation.md)和[原则](../research/lc4_spatial_decomposition_round1/principles.md)。M1普通CV R²=.4763–.7262，M2剩余能量24.34%–42.05%，主要残差BH p均.9208。总体A、附外推C警示、B未满足；不证明无其他结构，不声称功能迁移。全部预定CV/置换完成，未重跑旧B或执行动态碰撞/训练/机器人。前期审计原样保留，下一轮须独立方案与授权。
- **当前主线（2026-10-28 用户切换）**：[LC4 空间组织到方向性动作](../research/spatial_visuomotor_20261028/README.md)、[第一批实验方案](../research/spatial_visuomotor_20261028/experiment_plan.md)。A1/A2 和一次固定 B 已完成：官方公开输入索引及作者 MaleCNS 眼图建立独立定向格点 q；126 个 LC4 全部合格。H1/H2 获限定支持；BIO 主要 MAE 0.1507，差于 MOMENT 0.1141 和 SMOOTH 0.1217，H3/闭环扩展不获支持，不追加调参。见[正式报告](../results/spatial_visuomotor_20261028_02/report.md)、[执行记录](../results/spatial_visuomotor_20261028_02/execution.md)、[实现](../research/spatial_visuomotor_20261028/implementation.md)与[原则](../research/spatial_visuomotor_20261028/principles.md)。q 不是实测视觉角度。早期 `_01` 未就绪记录与全部历史结果保留；natverse 包仍仅为工具源码。
- [切换前主线快照](mainline_before_spatial_20261028.md)：旧结果与原状态保留；下列能力面板、退化及训练批次均为已完成研究。
- [可学习拓扑与损伤适应协议](learnable_adaptation_protocol.md)、[完整报告](../results/learnable_adaptation_20261028_01/report.md)、[实现](modules/learnable_adaptation_implementation.md)与[原则](modules/learnable_adaptation_principles.md)：trainable_rate_v2、二维动态物理避障，36配置/72次20轮候选/216次适应全部完成。O与R均值接近但区间宽，GRU/LSTM绝对学习及适应性能更高；O没有独有少样本更新优势，不支持本轮后直接做motif定位。历史批次不改写。
- [T1F感知退化报告](../results/malecns_history_v1/degradation_20261027_01/report.md)、[实现](modules/degradation_implementation.md)与[原则](modules/degradation_principles.md)：34,560条正式trial完成。O/FF保持率面积=.9581/.9608，八张重连clean全弃权、Retention=NA；M3为宽泛corridor，唯一add-back未提高整体面积。
- [当前唯一主线](current_mainline.md)：当前问题、下一步边界和停止条件。新研究以此为准。
- [独立功能评估与研究纠正](independent_function_reorientation.md)：优先回答能力、网络独立贡献和真实接线优势；局部发放不再是项目级门槛。
- [独立计算能力面板 V1](malecns_independent_capacity_v1.md)及[用户补充](capacity_v1_amendment.md)：固定rate动力学、分类型输入校准、T1F融合、阴性诊断探针；2,768条网络记录已完成。
- [V1能力结果](../results/malecns_history_v1/capacity_v1_20261027_01/report.md)与[解释](../results/malecns_history_v1/capacity_v1_20261027_01/interpretation.md)：空间传递成功；T2超过直达但低于普通滤波；融合/报警未胜相称强基线，诊断结果分开报告。
- [V1实现](modules/capacity_v1_implementation.md)与[原则](modules/capacity_v1_principles.md)：合成输入、主输出、接口校准、对照与探针入口。
- [V1 文献与本地依据](capacity_v1_literature.md)：MaleCNS正式资源、感觉运动建模、视觉特征整合，以及与训练边权路线的区别。
- [结构先行方案](structure_first_experiment_plan.md)：PFNd/PFNv→hDeltaB 的 64 条输入对齐小试已完成并停止，0/4 端口通过。
- [PFN 小试结果](../results/malecns_history_v1/pfn_alignment_20261027_01/report.md)与[解释](../results/malecns_history_v1/pfn_alignment_20261027_01/interpretation.md)：上游 PFN 激活，下游 hDeltaB 无脉冲；不能据此否定生物机制或比较拓扑优劣。
- [PFN 小试实现](modules/pfn_alignment_implementation.md)与[原则](modules/pfn_alignment_principles.md)：冻结输入、模板、记录和停止条件。
- [本地结构证据](../results/malecns_history_v1/structure_design_20261027_01/report.md)：四路覆盖、PFL3 中继、标签边界和严格交换可行性；无新增模型分支。
- [结构准备实现](modules/structure_design_implementation.md)与[原则](modules/structure_design_principles.md)：只读分析代码及证据层级。
- [Same/Different 方案](same_different_discovery_plan.md)：共同末项四序列任务已完成 384 条历史；保留冻结设计及结果入口。
- [Same/Different 结果](../results/malecns_history_v1/same_different_20261027_01/report.md)与[解释](../results/malecns_history_v1/same_different_20261027_01/interpretation.md)：O 与 W1 接近，尚无稳定结构优势。
- [Same/Different 实现](modules/same_different_implementation.md)与[原则](modules/same_different_principles.md)：输入、20 个固定读出、G 指标和交互分析。
- [PFL3 功能发现方案](pfl3_function_discovery_plan.md)：O/W 首批对照已完成，保留冻结时序读出、扰动与后续结构定位设计。
- [PFL3 O/W 结果](../results/malecns_history_v1/pfl3_discovery_20261027_01/report.md)：四图主要稳健性分数相同；[判断边界](../results/malecns_history_v1/pfl3_discovery_20261027_01/interpretation.md)。
- [PFL3 功能筛查实现](modules/pfl3_discovery_implementation.md)与[设计原则](modules/pfl3_discovery_principles.md)：运行、分析、输出与解释边界。
- [PFL3 研究依据](pfl3_research_basis.md)：14 项原始研究／方法文献、本地事实及待检验解释。
- [旧原生输出行动设计](next_action_plan.md)：已完成的 Phase 0 历史方案；其中 DN 前置条件已由新目标替代。
- [原生输出诊断报告](../results/malecns_history_v1/output_feasibility_20261027_01/report.md)：48 条原图历史的逐内部步记录、阴性结果与停止结论。
- [输出诊断实现](modules/output_feasibility_implementation.md)与[设计原则](modules/output_feasibility_principles.md)：记录出口、运行／分析入口、数据格式和验证边界。
- [冻结与停止路线](frozen_routes.md)：旧导航、机制探索及 Q1/Q2 批次的核心结论与报告入口。
- [工程精简说明](精简说明.md)：当前副本范围、验证边界及来源。

## 运行参考

- [手动 Gazebo 可视化实验](手动可视化实验.md)：既有仿真控制链的操作方法；不代表当前研究主线已转入机器人实验。
- [WSL Jazzy 环境](wsl_jazzy_environment.md)：本地 ROS 2 Jazzy / Gazebo Harmonic 环境信息。

旧方案、重复进度记录及历史模块说明已从 `docs/` 清理。实验协议、结果、执行故障与源码快照保留在 `results/`，不以本索引替代原始证据。
