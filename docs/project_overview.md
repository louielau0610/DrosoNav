# S/P与Go2：项目概览

唯一主线是S/P在三维Go2中的控制、效能辨识与招募。旧项目已删除，仅有[冻结摘要](frozen_directions.md)，默认无需阅读。

## 当前结果

- **运动能力与避障探索完成首轮评审（2026-11-05）。** [研究裁定B](../research/dna_steering/capability_navigation/research_decision.md)：广义思路已被研究，及时辨识与安全窗口的窄问题待检验。新增冻结执行器480响应分支，未训练；E6零速目标未建立可靠停车，未继续障碍实验。见[五份研究交付](../research/dna_steering/capability_navigation/README.md)、[实现](modules/capability_navigation_implementation.md)／[原理](modules/capability_navigation_principles.md)。没有正式视觉或导航收益证据，旧E0–E7数据不覆盖。

- **E7有限收尾已完成（2026-11-05）。** 12672研究分支、128源运行、384完整开发回合、6头拟合，研究零跌倒；长/短监督与一次在策略修订仍有航向/速度/恢复取舍，修订未恢复1/32。已停止升级，未补齐其余种子、未打开1443301、未启动eta；暂用冻结E6 closed_action并保留E5 current速度参照。见[报告](../research/dna_steering/e7_results.md)、[交接与一页视觉接口](../research/dna_steering/e7_handoff.md)、[协议](../research/dna_steering/e7_protocol.md)、[实现](modules/e7_implementation.md)／[原理](modules/e7_principles.md)。后续问题为相同视觉下能力变化何时改变避障动作、反馈何时需要预测；未测最大转向/制动能力，未运行视觉系统。独立控制论文核心证据尚不足。

- **E6已完成。** 52800保存研究分支、48拟合头、3296连续回合，研究零跌倒；20最终头在1343301、32世界、5种子的2240确认回合前冻结。相同S/P/33候选下，100ms闭环标签改善绝对航向，主要是一般跟踪且有速度代价；效能相对当前观测+上一拍动作的额外故障航向收益0.008064，主要99.1667%区间[-0.000427,0.017567]，5种子同向但恢复无优势。主线收敛功能原语与简单闭环，暂停轻量TER升级；确认已打开冻结。见[报告](../research/dna_steering/e6_results.md)、[交接](../research/dna_steering/e6_handoff.md)、[协议](../research/dna_steering/e6_protocol.md)、[实现](modules/e6_implementation.md)/[原理](modules/e6_principles.md)。

- **E5持续跨腿控制完成。** 复用E4数据改决策目标（20模型），新协调分支14784条、25新决策头、3776连续回合均完成，研究评价零跌倒。32新世界、5种子的1243301确认中，current相对冻结ff故障/恢复航向净收益0.012694/0.007613，99.5%区间均为正；其主要是一般跟踪。功能路由未超越合理训练普通控制，效能/协调有速度和抗扰局部收益但恢复/航向取舍明显。事后固定权重限制候选进一步显示协调可改善速度却损害航向。确认已打开冻结；下一步优先闭环决策目标和恢复退出，不扩大TER。见[结果](../research/dna_steering/e5_results.md)、[交接](../research/dna_steering/e5_handoff.md)、[实现](modules/e5_implementation.md)/[原理](modules/e5_principles.md)。
- **E4-A/B首轮完成，未进入完整TER适配。** 已执行5440个研究短分支、128段源运行、4条快照验证及20个有限动作预测模型；研究分支零跌倒。扩大动作覆盖后知情航向收益约0.000741 rad·s，历史/分数虽降低预测误差，却未稳定改善实际候选选择；自然观测歧义不足且动作排序泛化仍弱。正式确认1143301未生成。见[结果](../research/dna_steering/e4_results.md)、[交接](../research/dna_steering/e4_handoff.md)、[实现](modules/e4_implementation.md)/[原理](modules/e4_principles.md)。此前[E3审计](../research/dna_steering/e3_audit_for_e4.md)未发现改变E3主结论的数值问题。下列早期“尚未确认”状态保留历史上下文，不代表当前状态。
- **E3恢复与神经适配阶段完成。** 接续20个模型，补充5个原表示TER等预算适配组；1024回合新开发和4608回合独立确认（`1043301`、5种子、16基础世界）全部完成，确认零跌倒。恢复组合修复消除本轮阈值未恢复，适配改善真实运动；校准TER故障/恢复航向IAE为0.490599/0.249386，未稳定超越原表示适配TER、适配池化或前馈。效能消融及事后故障增量有小幅收益，支持保留机制支线，不支持当前架构升级。当前动态基线保留功能前馈/池化。见[正式报告](../research/dna_steering/e3_control_results.md)、[交接](../research/dna_steering/e3_control_handoff.md)、[协议](../research/dna_steering/e3_control_protocol.md)。1043301现已打开冻结；下列早期E2/E3机制措辞应按最终报告的任务边界理解。
- **E3相位校准与第二轮开发比较完成。** 新增共享20系数名义残差模型，64个健康物理回合中32个用于拟合、32个独立留出；留出去共模残差RMSE由0.153704降至0.048511。新开发世界1042201完整交叉四腿/两方向/两任务，六神经方法×两个冻结种子及三人工方法共960回合；校准TER名义招募误触发由32.7%降至5.7%，但故障/恢复期航向未改善。原人工教师有1次跌倒，其余方法零跌倒；不采纳当前恢复门控，不启动大规模重训。详见[最新报告](../research/dna_steering/e3_phase_results.md)。正式确认1043301未生成。
- **E3框架与首轮开发先导已完成，未正式训练/确认。** 独立 `go2/e3_*.py` 研究转向中途单腿损伤、恢复及补偿退出；复用E2冻结模型，两个基础世界、一个模型种子、九方法共72回合，零跌倒。首个证据门控恢复候选表现更差，保留失败并优先研究名义残差校准。见[E3协议](../research/dna_steering/e3_protocol.md)、[交接](../research/dna_steering/e3_handoff.md)、[实现](modules/e3_implementation.md)/[原理](modules/e3_principles.md)。E3协议限定下述E2机制解释：221仅计网络参数，局部观测是足端位置，关节故障是站立位保持混合；既有结果不证明TER普遍必要。
- **E2未知单腿执行效能辨识与跨腿招募支线已完成（独立研究支线，E1主线冻结）。** 在完全保留E1的S/P解码器、公共低层与冻结模型作为基线的前提下，开展了三阶段实验（结果目录`results/go2_e2_adaptation_20261104_01`）：（1）阶段1三维物理探针（种子`910101`，80场景，1,200回合）证明单足打滑`foot_slip`因无水平支撑阻力仅损失`<3.1%`偏航，而支撑接触完整下的单腿推进损失`prop_loss`、内侧制动损失`brake_loss`与大腿关节瘫痪`joint_paralysis`使E1模型偏航下降`15%–38%`；单腿自增益`fault_only`恢复近0%，而跨腿健康腿重分配`healthy_only`可100%恢复标称转向，且基于解码器解析雅可比与跨腿截尾共模消去的`CausalEfficacyTracker`仅凭标准观测`obs=(g, local)`即实现`100%`故障腿/通道辨识；（2）阶段2与3在7种架构×5新种子（`3301–3305`）及独立确认集（`943301`，128场景）上证实：功能坐标在所有层级显著优于普通网络（`functional_memory`比`generic_memory`改善`response_cost` `+0.443`，`functional_pooled_memory`比`generic_cross_gru`改善`+0.669`），但逐腿独立网络存在“故障腿局部感知、健康腿跨腿失联”的结构性盲区；在严格等参数量（221p，`20 -> 10 -> 1`）下，显式时序效能表征与跨腿招募`ter_efficacy_recruitment`显著优于原始跨腿池化`functional_pooled_memory`（故障`response_cost` `2.257` vs `2.363`，95% CI `[+0.036, +0.172]`；故障转向`directed_yaw_15` `0.382` vs `0.362 rad`，95% CI `[+0.010, +0.029]`），三项固定权重因果消融（`ter_no_eta`、`ter_scrambled_leg`、`ter_healthy_clamped`）证实其99.97%的收益来自基于精确单腿效能归因的健康腿跨腿重协调。详见[E2交接](../research/dna_steering/e2_handoff.md)与[E2结果](../research/dna_steering/e2_results.md)。
- **E1偏航响应修复与同域可达已完成（冻结主线基线）。** 在不改动`policy.py`、`go2/control.py`或S/P动作域的前提下，证明主线S/P接口完全可达快速偏航（阶段0同域因果教师1.5s偏航`0.41489 rad`、特权打靶`0.45077 rad`、0跌倒）；完成6方法×5新种子（`2301–2305`）匹配训练及全新确认集（`843301`，7,200确认回合）评估。修复教师与事件相对响应目标（`response_cost`）后，181参数`functional_repaired`相比E0对照`functional_e0_control`的`response_cost`净收益`+0.57720`（98.33% CI `[+0.24239, +0.91236]`），1.5s偏航从`0.13440 rad`升至`0.34175 rad`（`turn_start`/`reversal`/`combined`达`0.419–0.426 rad`），延迟从`0.75191 s`降至`0.42783 s`，0跌倒；功能坐标先验显著优于同参数`generic_repaired`（`+0.88187`）与170p `generic_gru`（`+1.03337`），且161p前馈`functional_ff`表现持平。读[E1交接](../research/dna_steering/e1_handoff.md)与[E1结果](../research/dna_steering/e1_results.md)；另设独立支线[side_branch_yaw](../research/dna_steering/side_branch_yaw/REPORT.md)（未合入主线）验证双向步幅解码对原地支点前漂的消除。
- **E0已完成。** 7方法×5种子、每模型128轮；9,800次冻结确认、640次健康腿干预、800次背景评价。修复包未检出整体收益；功能坐标有有限预算、限定结构的先验价值。更多优化出现综合代价下降、实际偏航进展下降的取舍；按需读[E0交接](../research/dna_steering/e0_handoff.md)、[结果](../research/dna_steering/e0_results.md)、[分析](../research/dna_steering/e0_interpretation.md)及[实现](../research/dna_steering/e0_implementation.md)。
- **Go2基线完成。** 三方法×三种子，1200次示范拟合+16轮闭环搜索；有限预算方向增量，速度优势未稳定建立，转向过渡仍有瓶颈。[基线报告](../research/dna_steering/transfer_report_20261103.md)。
- **辨识完成。** 52,656条短分支：瞬时重叠、时间互补，接触/执行器影响效能；有界跨腿替代多数可行并有失败。[完整报告](../research/dna_steering/results/go2_sp_identification_20261103_01/report_zh.md)。
- **TER为候选。** 3,680参数效能头、成熟结果局部RLS、有界招募及126条新分支；未完成完整序列模型、跨状态快适应或闭环训练。[设计与结果](../research/dna_steering/temporal_recruitment_research_20261103.md)。

## 模块

数据流：任务/测量 → 独立S/P网络 → 滤波/足轨迹 → IK/PD/公共姿态低层 → MuJoCo → 接触/身体结果。

| 位置（相对research/dna_steering） | 责任 |
|---|---|
| policy.py、statistics.py | 当前网络与配对区间，无旧平面依赖 |
| go2/control.py、run.py | 模型、物理、解码与回合 |
| go2/experiment.py、replay.py | 训练、权重、确认与重放 |
| go2/e0_*.py | E0序列训练修复、因果数据、匹配搜索与冻结确认 |
| go2/e1_*.py | E1同域可达探针、支撑相定理验证、因果教师/响应目标修复与新确认集评估 |
| go2/e2_*.py | E2独立研究支线：未知单腿执行效能因果辨识、跨腿S/P重协调与TER等参数对照 |
| go2/e3_*.py | E3动态损伤环境、恢复估计候选、冻结模型比较与分段评价 |
| go2/e4_*.py | E4同状态分支信息价值、自然历史动作预测及阶段判别 |
| go2/e5_*.py | E5期望遗憾学习、协调候选、持续神经反馈与确认统计 |
| go2/e6_*.py | E6配对时域分支、有限在策略聚合、公平效能输入、恢复因果诊断及五种子确认 |
| go2/e7_*.py | E7完整尾段与短前缀物理监督、四项minimax目标、一次在策略修订、配对开发统计与预算 |
| side_branch_yaw/ | 独立支线：双向步幅与侧向展宽解码探针（严格隔离，未合入主线） |
| go2/identification*.py | 快照、配对探针、替代与分析 |
| go2/temporal_*.py | 候选机制及有限实验 |
| results/go2_engineering_20261102_03 | 最终公共平台 |
| results/go2_comparison_20261103_01 | 9模型、示范、确认与轨迹 |
| results/go2_sp_identification_20261103_01 | 辨识数据、失败、分析及报告 |
| results/go2_temporal_mechanism_20261103_01 | 效能头、分支与结果 |
| results/go2_e0_20261103_01 | E0完整协议、训练权重/优化器、冻结确认、干预、学习曲线与视频 |
| results/go2_e1_response_20261103_01 | E1同域可达、30模型训练、7,200回合独立确认与因果分解 |
| results/go2_e2_adaptation_20261104_01 | E2三维物理效能探针、35模型训练、独立确认集`943301`与TER因果消融 |
| results/go2_e3_recovery_pilot_20261104_01 | E3首轮72回合开发先导、轨迹及未通过的恢复门控候选 |
| results/go2_e3_phase_calibration_20261104_01 | E3健康残差训练/留出轨迹、20系数共享校准模型 |
| results/go2_e3_phase_development_20261104_01 | E3独立开发960回合、校准/门控对照、恢复更新次数诊断 |
| results/go2_e3_adapted_models_20261104_01 | 已完成的四方法×五种子适配模型，保留原样 |
| results/go2_e3_original_adaptation_20261104_01 | 原表示TER五种子等预算适配、语料及阶段权重 |
| results/go2_e3_recovery_adaptation_dev_20261104_01 | 新开发1042202，1024回合恢复/适配机制比较 |
| results/go2_e3_recovery_adaptation_study_20261104_01 | 确认前协议、25模型副本、来源与源码快照 |
| results/go2_e3_recovery_adaptation_confirmation_20261104_01 | 独立1043301，4608回合、全部轨迹、配对区间及机制诊断 |
| results/go2_e4_information_probe_20261104_01、_02 | 同状态知情动作价值、小幅与预定覆盖修订两批开发 |
| results/go2_e4_history_train_20261104_01、go2_e4_history_dev_20261104_01 | 独立训练/开发自然历史、物理候选结果及快照 |
| results/go2_e4_history_predictors_20261104_01 | 20个有限动作预测器、全部选择、训练协议及描述区间 |
| results/go2_e4_stage_report_20261104_01 | 阶段预算、预测质量、种子诊断、图表与结题状态 |
| results/go2_e5_decision_reuse_20261104_01 | E4数据同规模改目标的20模型与对照 |
| results/go2_e5_coordination_probe_20261104_01、go2_e5_coordination_train_20261104_01、go2_e5_coordination_dev_20261104_01 | 协调/范数/持续时间探针，自然训练与独立开发 |
| results/go2_e5_coordination_models_20261104_01、go2_e5_frozen_study_20261104_01 | 25决策头及确认前模型/协议/源码冻结 |
| results/go2_e5_continuous_dev_20261104_01、go2_e5_continuous_confirmation_20261104_01 | 持续闭环开发及2880独立确认回合、全部轨迹 |
| results/go2_e5_teacher_reference_20261104_01、go2_e5_axis_intervention_20261104_01、go2_e5_final_analysis_20261104_01 | 人工参考、事后候选集合干预与最终物理预算/统计 |
| results/go2_e7_initial_*_20261105_01、go2_e7_onpolicy_*_20261105_01、go2_e7_revised_*_20261105_01 | 两来源种子初始/修订物理数据、6拟合头、384完整开发回合与轨迹 |
| results/go2_e7_final_analysis_20261105_01 | 全部候选配对统计、逐种子/工况、描述区间、身体/命令图、模拟时间及停止记录 |
| results/go2_side_branch_yaw_20261103_01 | 独立支线解码对照结果与图表 |

重复源码副本已删除，执行使用规范源码；当前物理记录与权重保留。提取前后9模型递归输出及一个6.4秒物理回合完全一致。

## 工作入口

[运行](../research/dna_steering/go2/README.md)；[控制实现](modules/go2_implementation.md)/[原理](modules/go2_principles.md)；[辨识实现](modules/sp_identification_implementation.md)/[原理](modules/sp_identification_principles.md)；[TER实现](modules/temporal_recruitment_implementation.md)/[原理](modules/temporal_recruitment_principles.md)。

目标速度/航向只进入高层；自由基座无外部支撑。当前均为仿真。低P不证明结构缺陷，反冲不等于净推进，配对校准不等于在线适应。已打开的E0确认集（`743301`）与E1确认集（`843301`）均已冻结，不得用于后续选参。

代码、接口和结果状态变化同步概览与模块文档；校验只针对实际风险。

原始结果通过交接文档按需定位。.ignore使默认代码搜索跳过results，避免枚举大量轨迹；不影响Git、模型加载或直接读取。需要检索具体结果时使用rg --no-ignore和明确批次目录。
