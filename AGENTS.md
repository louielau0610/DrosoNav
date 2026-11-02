## 最新结果：稳定性、功能先验与平面四足验证完成（2026-11-02）

本轮用户授权全部完成。入口research/dna_steering/stability_handoff.md，主结果results/coordination_stability_20261102_01/confirmation/interpretation.md，四足results/quadruped_principle_20261102_01/confirmation/interpretation.md。五新种子601–605，六足13组各960更新（开测前从720统一延长一次），四足四组各360，共85拟合/69600完成预算更新。两套主确认192基础情境/864配对场景/129600累计预算回合，另1280查询、640需求闭环、1440急性回合。两项新实现检查通过，历史控制源码/结果保持原样。

同一新批原架构困难覆盖将.18/.085通过由64.6%（种子0–100%）提高至五种子100%，速度MAE .02960→.01703，校正区间支持改善；长梯度窗口无稳定速度增量。完整当前状态功能坐标FF/递归均有匹配容量的学习与泛化增量，但原压缩观测组无普遍坐标优势，C/A很强，特殊接触补偿未建立。tau=.11下原覆盖网络最差种子仍16.7%，完整状态功能递归与C/A五种子均100%。四足慢条件原网络94.2%对C/A100%，仅证明平面接口与学习可迁移，不代表Go2/三维/实机或已有权重迁移。全部模型/失败/预算/源码保留，两套测试均已打开，不在此批继续选参。后续新研究须用新独立场景，不以Bio第一或新增神经元为目标。以下均为历史状态。

## 历史结果：五种子复现与机制实验完成（2026-11-02）

最新用户授权已完成。入口research/dna_steering/replication_handoff.md；results/coordination_replication_20261102_01的completion.json与confirmation/interpretation.md为当前状态。十方法50拟合各720更新、36000逐拟合更新/7200批量Adam调用，552配对场景/108基础情境/27600主回合，另800需求回合和1080急性回合；三项必要实现检查分别通过。旧分布roles89.7%/最低80%、C/A85%；均匀慢roles61.3%/种子11.7–100%，相对generic的99%主区间含零。记忆有条件增量、普通有状态C/A接近；故障期间局部反馈特异优势未确认，不把急性损伤当不可替代性。保留功能坐标学习先验研究，收缩特殊Bio普遍优越。四足仅有小规模仿真原则验证价值，未执行四足/三维/实机/MPC。全部历史/权重/失败/源码保留，已开测试不调参。后续按用户新授权使用新数据继续，不以旧停止记录阻止新任务。以下均为历史状态。
## 当前任务：五种子复现与机制实验执行中（2026-11-02）

用户已新授权保持架构，直接进行至少5种子、强人工参考和独立高速度×慢执行器/接触泛化实验。入口research/dna_steering/replication_protocol.md；批次results/coordination_replication_20261102_01。五种子501–505独立初始化/采样；十方法50拟合为计划，当前训练中，不冒充已完成。完整状态人工前馈基线的开测前补充在protocol_amendment.json。批量独立梯度/相同力学检查及新前馈属性三项分别通过；8慢执行器可达性样本通过。保持旧模型/数据，未生成新确认测试。后续按新协议冻结、检验条件性先验与递归/反馈贡献，并据结果判断四足迁移；不以Bio排名第一为目标。下面停止/不自动新批记录是历史，不能覆盖本轮授权。
## 最新结果：协调第一阶段完成（2026-11-02）

最新用户授权第一阶段执行已完成。入口research/dna_steering/coordination_handoff.md；结果results/coordination_stage1_20261102_01/confirmation/result.md与interpretation.md。公共B=.03，解耦目标/归一化目标，15可达性样本全通过；八网络480/两分配器240，共4320正式更新，225独立测试世界2250回合，另8世界160需求回合，三个针对性检查分别通过。原语有效协调速度；慢伺服主通过100%对同169参数generic83.3%，组合98.9%对92.2%但描述区间含零。ID人工速度精度更好，优势主要是高需求覆盖/尾部，阈值敏感；收缩为条件性功能坐标先验，不主张生物独有或全面优越。所有模型/源码/240预算状态/失败保留，测试已打开不再调参。分配器受限且弱，完整MPC/五种子/重训结构消融/三维未执行。下一阶段仅建议固定慢伺服现象复现，不自动追加模块或新批。以下是历史状态。
## 最新结果：v2.2架构重构与初测完成（2026-11-02交接）

最新用户授权实际实现/初步训练。当前roles_only：任务无关常量基础幅度、170参数S/P递归群体直接输出六腿目标；无PID残差。设计research/dna_steering/recruitment_design.md，最新results/primitive_v22_20261101_01/confirmation/interpretation.md。新数据6模型360更新、64测试世界768回合，另8世界96需求诊断回合；六项必要检查分别通过。相对同参数generic_roles有短预算方向学习信号，精度不及218参数动态共同驱动no_filter，速度需求未造成有效原语重分配；不宣称生物自适应优势或实机能力。所有源代码/权重/失败保留，不重开测试调参。后续recruitment_experiments.md与handoff规定先做公共动作域可达性、解耦需求和强人工参考；QP/MPC及三维迁移未实现。以下记录为历史，不覆盖最新任务状态。
## 当前结果：神经运动原语v2.1架构重构/初步实训完成（2026-11-01）

最新用户已授权实际实现训练，取代前次仅设计。独立primitive_core/run/compose/analysis；神经共同驱动+缩步/扩步直接控制六腿目标，无PID残差。入口research/dna_steering/recruitment_design.md；正式results/primitive_v21_20261101_01/confirmation/result.md与interpretation.md。20模型/1200更新、64独立测试世界/1664回合。测试前纠正无记忆定义，原去低通保留为no_filter，补做真正无历史版本；旧批次完整保留。开发预选no_filter；不在已开测试调参。完整模型相对同容量通用网络有有限预算方向学习收益，但速度/工作折中、局部反馈无净收益、扩步可部分替代。平面模型无三维平衡/真实承重，不能称实机或真实回路复现。初始4项数值检查及补充1项通过，不重复历史检查。后续按新版handoff推进，旧v1文档存*_v1.md。

## 历史任务：v1设计准备，未执行实验（已被新授权取代）

用户新授权重新研究神经招募、设计算法及实现；随后明确“实验只需要设计，到时候交给 sol high 执行”。入口 research/dna_steering/recruitment_design.md、recruitment_handoff.md。当前已准备12类结构、合成场景、开发/冻结/确认执行器；5项必要数值检查通过。未启动训练/科研实验，未生成本轮性能结果。新主张是生物约束作为先验，非 DNa02→DNa01 串行接管或在线系统辨识；精确人工坐标实现必须等价。历史批次继续只读，新研究不使用旧已打开测试调参。本轮不得自动启动实验或派代理执行；后续执行由用户交接。

## 当前结果：结构归约与真实生理数据初步验证完成（2026-10-31）

用户已授权推进的小阶段完成，入口 research/dna_steering/structure_physiology.md，结果 results/structure_physiology_20261031_01/result.md（相对该模块）。48旧开发世界×4结构×2实现=384次闭环，去竞争后普通双极点可逐值复现，去慢直流增益为零，交换为正权重双低通。公开 Dataverse v1.2 的20动物×120s原始前缀全部获得；60次动物留出评价，内层共6060候选记录。约束/通用/静态平均NMSE .965335/.909363/.973901；约束减通用 +.055972，动物配对描述性95%区间 [.014141,.103112]，13/20动物更差；约束未稳定优于静态。只用前20s校准基线。原作者谱核2/23因无输入变化不可识别，其余有限输出也未建立可靠生理复现；5/29通道低检出率标记全部保留。建议收束当前具体Bio性能优越/不可替代主线，不追加有利寻优。此初步验证不否定真实DNa生理功能；完整原始分析复现和脉冲真值校验仍缺。Phase3核心未改、最终测试未重开、旧FlyNav保留；没有MaleCNS权重或连接价值主张。

## 当前结果：DNa01/DNa02 Phase 3 完成（2026-10-31）

用户授权的四消融、原参数直接干预/同预算重新整定、有限 GRU 修复、冻结和一次独立确认均已完成。入口 research/dna_steering/README.md、phase3.md；正式 results/phase03_20261031_01/confirmation/result.md。144 独立基础世界、42 冻结实例、6048 回合。去快/去慢重新整定误差 +8.8%/+283.7%，后者 66/144 失败；竞争及快慢交换不可替代性未获支持。完整 Bio nIAE .068804、失败3/144，PID .068037、2/144，未证实 Bio 稳定优越。全部统计以世界配对，不将优化种子视为独立样本。GRU 固定一次修复配方未全面稳定，按开发规则保留原正常种子。最终测试已打开，禁止在该批继续调参或改选择规则；不追加搜索寻找有利结果。旧 FlyNav 和历史批次保留。无真实 MaleCNS 权重或拓扑价值结论。以下为历史阶段。

## 当前用户主线：DNa01/DNa02 转向控制（2026-10-30）

用户最新指令优先：独立 research/dna_steering/，先完成 Phase 0–1，旧 FlyNav 保留不改。入口 research/dna_steering/README.md；不生成额外大审计。Phase 1 仅开发集整定与真实闭环，MLP/GRU/MPC、同预算神经训练及独立确认属于后续 Phase 2–3。公开原始注释已核实四个 DNa 身份，注意 DNae001 的旧 DNa01 别名冲突；新邻接 API 401，当前控制器仅 Level A，不用真实突触权重。历史结果只读，运行另建目录，代码以版本名及源码副本记录；不得输出哈希值。以下为历史授权与结果，不覆盖新主线。

## 当前结果：工程修复与训练完成（2026-10-30）

最终results/flynav_v03_engineering_20261030_03：六模型各1600更新；120全新确认世界/三种子，1440实际回合。Bio/Small到达均93.1%，碰撞3.1%/2.8%，超时3.9%/4.2%；同世界旧BC明显较差。模型在models/，报告report.md，代码engineer_*。当前为视觉跟踪＋运动学候选＋神经评分的混合控制器，不宣称端到端学物理或真实LC4独特收益。已达到本轮工程门槛，保留全部失败。确认已打开，不在其上改参数；下一项结构或工程试验使用新批次。旧目录仍只读。当前任务实际完成，不再停留科研审计。

## 当前授权：工程修复与训练（2026-10-30）

用户明确要求停止科研审计，直接修复视觉、采样、时序控制状态及模型选择，实际训练Small/Bio、独立开发闭环迭代，最终新测试确认。允许合理改网络与超参数；不逐步请求许可。旧“只诊断/不训练”限制已被取代。入口research/flynav_v03/engineer_*与docs/current_mainline.md；历史结果仍只读，不在旧正式测试调参。

## 当前结果：Dynamic Curriculum DAgger完成（2026-10-30）

FlyNav v0.3仍唯一活跃。新用户规格的M0–M4全部实际完成：36模型/73728更新、180新主世界/12运动关键世界、9060真实评价。当前课程NO-GO：Bio到达−3.5个百分点[−5.6,−1.3]，全部Bio课程均选r0；Small Static55.6%到达/43.5%碰撞为最高到达点估计，仍不可靠。主线docs/current_mainline.md，正式results/flynav_v03_dynamic_dagger_20261030_02/report.md及interpretation.md；下一步训练侧可辨识性/覆盖/择模诊断见dynamic_next_steps.md。保留历史反证，不在已用测试世界调参，不把旧BC行为归于新课程或声称真实LC4独特优势。当前不自动启动下一批、扩模型/GRU/RL、多巴胺、静态寻优或ROS硬件。以下均为历史阶段。

## 当前结果：Recovery Replay A完成（2026-10-30）

FlyNav v0.3仍唯一活跃。R0–R5已实际完成，正式结果results/flynav_v03_recovery_A_20261030_02/report.md、interpretation.md。15%均衡/受限采样NO-GO：Bio到达−3.6个百分点、碰撞+5.8；同起点到达−6.5。保留同期Standard；B揭盲前条件未触发，不因负结果临时新采集。不得在已用120主世界/180恢复世界调参或另选测试检查点。下一步仅建议训练侧标签/可干预性诊断，需新规格才开新试验；当前不扩模型/GRU、多巴胺、静态LC4/固定LPLC2或ROS2/实机。协议research/flynav_v03/recovery_protocol.md、主线docs/current_mainline.md。历史目录全部保留，以下状态为旧阶段。

## 当前结果：DAgger已完成（2026-10-30）

FlyNav v0.3为唯一活跃主线。M0–M5已完成，正式4轮×3种子、60新世界、五类同源OOD；见results/flynav_v03_dagger_20261029_01/report.md及interpretation.md。Bio28.9%到达/50.0%碰撞；Small35.0%/39.4%更好。DAgger相对同预算BC-extra净到达+22.8个百分点，碰撞改善未确认；不能宣称真实LC4额外价值或可靠避障。下一项建议恢复状态分层采样，当前不启动下一批、ROS2/硬件、多巴胺、静态LC4或固定LPLC2。保留所有历史结果及本批0–4轮权重，不在已用测试集选型。以下状态均为历史。

## 最新研究状态（2026-10-29 正式结果）

FlyNav v0.3仍为唯一活跃主线。已执行首批风险、BC、多巴胺三种子对照及新留出场景的启动平衡续训。见 docs/current_mainline.md 与工作区 FLYNAV_V03_EXPERIMENT_REPORT_20261029.md。真实先验/多巴胺额外收益未获支持，闭环仍不可靠。下一项优先同预算DAgger与学生状态覆盖；不重跑历史静态/固定LPLC2，不因BIO未胜出而按测试调参。以下交付分工状态为历史。

## 最新执行分工（2026-10-29）

用户要求本轮完成 FlyNav v0.3 核心代码、网络架构、复杂训练设计及研究决策，其余执行交给 Sol High。多巴胺/PPL1-inspired 局部可塑性已纳入 v0.3；现有梯度训练为比较基线。参阅 research/flynav_v03/sol_high_handoff.md。只完成工程冒烟，正式三种子大批未运行；不得把原协议的全量计划写成已完成。

# 当前用户授权：FlyNav v0.3（2026-10-29）

唯一活跃主线为 FlyNav v0.3。遵循根目录执行规格和 docs/current_mainline.md；已授权实际训练、强基线和二维闭环。以下旧批次的停止规则仅适用于历史任务。历史数据、代码和结果只读保留，不重复静态 LC4 或固定 LPLC2 实验。

## 历史治理与结果（非活跃）

# Fusion engineering rules

- This checkout is the sole active engineering mainline. Preserve the source project and historical results.
- LPLC2-inspired v0.2 is now complete in results/flynav_lplc2_v02_20261029_01: 700 groups/1400 videos, 3 seeds, 18 model/ablation variants, 3 availability views and old-test reference. Eight new checks passed; one affected matching check repeated after a real support-rule amendment. One global-rect ablation implementation correction was made before any test metrics, preserving initial arrays and recomputing only that ablation. See execution.md and actual protocol. L2 AP=.8489 vs L0=.7884, learned spatial=.9467; LC4+L2=.8793 vs MOMENT+L2=.9009. Direction mapping has descriptive intervention evidence; inhibition/branch integration individually remain unresolved; 80ms filtering hurt. Preserve negative findings and all snapshots. This task ends at report/recommendations; no robot closed loop, no parameter search or new connectome downloads.
- Current user task supersedes the previous testing-only scope: complete LPLC2-inspired v0.2 design and a new 700-group counterfactual benchmark, 3 training seeds, availability matching/perturbation, artificial/TTC baselines and mechanism ablations. See research/flynav_v01/v02_protocol.md and v02_design.md. Preserve old data/results and real LC4 weights. New LPLC2 pools are engineering abstractions, not extracted connectome synapses. Use a new result directory; do not select structure from test scores. Robot closed loop is recommendation-only in this task.
- Latest 2026-10-29 user scope is dynamic collision testing ONLY. One frozen 320-video physical sphere benchmark is complete in results/flynav_collision_20261029_01 (128 independent test videos, grouped splits); see research/flynav_v01/collision_protocol.md. Six new tests passed; no old experiments were rerun. BIO AP=.8514, MOMENT=.8757, MASK-only=.9333: no real-weight or complexity advantage established, and availability patterns confound attribution. Preserve this batch and do not tune it to seek a BIO win. This turn ends with the report; no real LPLC2 inhibitory-mechanism experiments or robot closed loop were started. Research question: whether local spatial computation and inhibition in fly vision can identify physical collision threats more accurately with lower model complexity. Earlier statements that the physical protocol is still pending are historical.
- Latest 2026-10-29 continuation completed shared-image encoding and an explicit bilateral q-stripe engineering projection in `research/flynav_v01/` (vision.py, projection.py, pipeline.py). See shared_video_design.md and results/flynav_shared_video_20261029_01/report.md. Seven new tests passed; eight synthetic image sequences produced 24 frame-pair records and 312 features. Both branches now consume the same image-derived flow. Projection is uncalibrated and discards vertical organization; biological missing metadata is unchanged. Low texture/darkening remain unknown, and translation/rotation errors plus partial-visibility false positives are retained. No collision labels, training or robot evaluation occurred. Next work is a separately specified physical-task protocol, retaining these failure conditions. Earlier statements below about shared encoding being next describe the previous core stage.
- On 2026-10-29 the user explicitly authorized advancing FlyNav LC4 + LPLC2 dual-path network design. The feature-level implementation is `research/flynav_v01/`; read its README, implementation.md and principles.md. Ten focused checks and six synthetic-flow diagnostics completed in `results/flynav_dual_path_core_20261029_01/`. LC4 uses audited real K/DN weights; LPLC2 is an engineered radial-opponency proxy, not a real LPLC2 connectome. Asymmetric visibility produces a translation false positive and is retained. Future work asks whether real connection organization supplies a mechanism inadequately replaced by specified simple artificial models and improves robot behavior; this is a research hypothesis, not guaranteed novelty. Earlier planning-only restrictions no longer block authorized dual-path development. Shared image encoding/projection and an independent physical-task protocol are next; current diagnostics are not collision, training or closed-loop results. Preserve all completed studies below.
- Current user-authorized LC4 spatial weight decomposition (structural levels 1-2 only) is complete through stages 0-4. The latest user instruction “继续推进直到4项都完成” authorized continuous stages 2-4, superseding earlier routine pauses; checks and freezing preceded fitting. See research/lc4_spatial_decomposition_round1/README.md and results/lc4_spatial_decomposition_round1_20261028_02/stage4/report.md. M1 random-CV R2=.4763 to .7262; M2 residual energy=.2434 to .4205, no positive q-local primary residual evidence (all six BH p=.9208). Decision A with C extrapolation warning; B not met. Keep audit _01 and all original results unchanged. No old B reruns, dynamic collision data, robots, closed loop or training. Static round finished; functional research requires a separate protocol and authorization.
- On 2026-10-28 the user explicitly switched the active research to LC4 spatial organization and directional action readout. Follow `docs/current_mainline.md` and `research/spatial_visuomotor_20261028/experiment_plan.md`. A1/A2 and one fixed B are complete in `results/spatial_visuomotor_20261028_02/`: official per-body public inputs and author MaleCNS eye maps supply independently oriented normalized column-grid q (not visual degrees); all 126 LC4 pass coverage. H1/H2 supported within scope; BIO band MAE .1507 is worse than MOMENT .1141 and SMOOTH .1217, so H3/closed-loop expansion are not supported. Preserve the earlier blocked `_01` and completed `_02`; do not tune or resample to seek BIO wins. Do not restart LPLC1 interface repairs or whole-graph training. The user-supplied `C:/Users/86138/Desktop/MaleCNS/malecns-master` is a natverse R source package, not a complete synapse dataset. Input coordinates must be independently grounded; spatial-association permutations are not strict topology rewires.
- Before new research, read `docs/current_mainline.md`, `docs/independent_function_reorientation.md`, and `docs/frozen_routes.md`. The user's current priority is MaleCNS task capability and independent network contribution, followed by topology advantage and mechanism localization. DN/PFL3/hDeltaB native spiking under one frozen LIF implementation is not a project-wide gate. Preserve completed negative batches without reinterpreting their endpoints; their stop rules do not prohibit separately defined model/interface calibration and capability studies. Distinguish useful task performance, network contribution, and Original-versus-matched-graph advantage. Input permutations are not strict matched rewires; decodability alone is not independent task performance.
- Distinguish offline decoding, native spiking output, and an explicitly designed artificial action readout. Do not claim connectome advantage, biological mechanism, or hardware reliability without direct evidence.
- The V1 capability panel and user amendments have completed all 2,768 network records in `results/malecns_history_v1/capacity_v1_20261027_01`. DNp01 remains primary; fixed rate dynamics, separately calibrated LC4/LPLC2 amplitudes both 54. T1 is 100%; T1F O S=.6927 below FF; T2 O S=.5938 above FF .3958 but below F250 .7813; T3 O S=.7344 below input baseline .8958. Negative-only preregistered probes are diagnostic, not replacement task results. This finite panel is complete; any new interface/task/topology confirmation needs a separately specified protocol. Keep all task results, not only favorable comparisons.
- The separately specified T1F sensory-degradation batch is complete in `results/malecns_history_v1/degradation_20261027_01`: 34,560 trials, 128 independent mirror pairs, frozen V1 dynamics/scales/readout. O/FF retention AUC=.9581/.9608; no overall O advantage established. All eight matched rewires have clean S=0 (all abstentions), so retention is NA and raw superiority is not evidence of slower degradation. M3 spans the full corridor including direct input-output edges; its ablation failure is not recurrence-specific necessity. The sole M3 add-back did not improve overall AUC. No tuning, new graphs, motif combinations or rescue runs are authorized by this completed batch.
- Use `docs/frozen_routes.md` for historical conclusions and `docs/project_overview.md` for operational documentation. Detailed reports, protocols, source snapshots, and execution records remain in `results/`.
- The execution-model recommendation remains GPT-6.1-Sol with high reasoning for the project; do not alternate models or add independent audit rounds. The user handles separate audits.
- Default `neuron_model=rate` and `matrix_mode=dense` preserve the existing baseline. LIF/CSR are explicit model/numerical interventions.
- Preserve both network stages and their input semantics in existing controllers and frozen studies. New research interfaces must follow their explicit protocol; the V1 visual-feature interface is separate and does not modify the production controller or historical trials.
- Only `nh_brain_1` may be used for local model assistance. Do not call or probe `nh_brain_2`, including as fallback.
- Keep candidate, recovery, guarded, final command, and measured motion distinct. `integration/reference_components` are alternative/reference APIs, not proof of production integration.
- `execution_gate` and `safety_shadow` are offline and disarmed by default; no hardware publisher is provided.
- New trials require new output folders, frozen source/configuration, and actual contact/stream-validity evidence. Historical code is method reference, not a runnable blanket suite.
