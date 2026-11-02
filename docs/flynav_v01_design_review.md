# FlyNav v0.1：设计理解与现有证据对齐

日期：2026-10-29。状态：设计接入与执行规划完成；本次没有新增科学实验。

设计来源：用户提供的 [Pasted text.txt](C:/Users/86138/.codex/attachments/70c6ff65-9ecb-4449-be3d-73fcf999bd33/Pasted%20text.txt)，文内名称为 `FLYNAV_V0_1_DESIGN.md`，版本为 `0.1-design`。原附件保留；本文说明设计与工作区现状的差异，不改写历史产物。后续工作见[执行计划](flynav_v01_execution_plan.md)。

## 1. 对研究目标的理解

FlyNav 要回答的是：连接组提供的空间加权，能否在共享视觉输入和受控读出容量下，改善独立定义的碰撞风险任务。证据链分为结构组织、动态功能、闭环效用三步；任何一步成功都不能代替下一步。

设计的计算链是：图像序列 → 共享运动特征 → 工程相机到柱投影 → 真实 LC4 输入核 → DN 权重读出；另设 LPLC2-inspired 径向运动拮抗分支，融合后交给工程策略。连接组层提供固定结构，视觉层提供运动估计，策略层负责动作，评估层独立计算物理真值。

LC4 的角扩张速度相关证据见 [von Reyn 等，Neuron 2017](https://www.sciencedirect.com/science/article/pii/S0896627317304749)。LPLC2 的局部径向运动拮抗与 looming 选择性见 [Klapoetke 等原始研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC7457385/)。这两项证据支持不同的启发来源，不能把 LPLC2 机制归给 LC4，也不能推出 DNp02/DNp11 是左右转向命令。

## 2. 当前状态比设计稿更靠后

已读取唯一工程主线的 `AGENTS.md`、主线记录、冻结协议、审计表和正式报告。以下是历史保存结果的核对，不是本次重新计算的结果。

| 设计稿中的状态或约定 | 本地实际证据 | 本次处理 |
|---|---|---|
| Stage 0–1 完成，等待 Stage 2 | [完成状态](../results/lc4_spatial_decomposition_round1_20261028_02/completion_status.json)记录 Stage 0–4 均 PASS；[正式报告](../results/lc4_spatial_decomposition_round1_20261028_02/stage4/report.md)与之相符 | 静态轮按已完成承接；不重跑或重新冻结 |
| 四个 `stage2_*` 文件名 | 已有同职责的协议、配置、检查及执行记录，文件名不同，见下一节 | 以现有正式文件为准，不制造第二套冻结版本 |
| 正式来源为 `b_01` | 实际数值源进一步定位为 `b_01/frozen_A/prepared_L.npz` 与 `prepared_R.npz` | 新读取器未来直接消费这两个来源，并保留轴身份 |
| 需寻找五项审计材料 | 五项均在 `results/lc4_spatial_decomposition_round1_20261028_01/` | 无需补造或重复审计 |
| 计划以七日连续推进至闭环 | 动态功能未建立，闭环具有明确前置条件 | 改为依赖里程碑，不承诺第5天必然进入闭环 |
| 示例要求摘要校验和提交标识 | 用户全局标准禁止写入哈希值 | 新记录采用版本、路径、时间、文件大小、配置与源码副本，不生成摘要值 |
| 根依赖文件可用于安装 | 历史审计记录根声明与实际实验版本不一致 | 后续独立环境准备时处理；本次不安装或修改依赖 |

这里的两个 `_01` 不能混淆：`spatial_visuomotor_20261028_01` 是早期未就绪结果；`lc4_spatial_decomposition_round1_20261028_01` 是有效的阶段0–1审计。按完整路径识别来源。

官方页面确认 MaleCNS v1.0 于 2026-06-08 发布，论文于 2026-09-03 发布，与设计稿的月份/年份表述一致。来源：[MaleCNS 官方项目](https://male-cns.janelia.org/)。

## 3. Stage 2 四项职责与现有正式产物

以下路径前缀均为 `results/lc4_spatial_decomposition_round1_20261028_02/`。

| 设计要求的文件 | 已有对应文件 | 状态 |
|---|---|---|
| `stage2_analysis_plan.md` | [stage2/protocol.md](../results/lc4_spatial_decomposition_round1_20261028_02/stage2/protocol.md) | 拟合前冻结，已执行 |
| `stage2_frozen_config.json` | [stage2/config.json](../results/lc4_spatial_decomposition_round1_20261028_02/stage2/config.json) | 已冻结，保留原值 |
| `stage2_validation_checklist.md` | 协议“阶段3及4检查与决策”、[implementation_checks.json](../results/lc4_spatial_decomposition_round1_20261028_02/stage2/implementation_checks.json)、[freeze_status.json](../results/lc4_spatial_decomposition_round1_20261028_02/stage2/freeze_status.json) | 有实际执行前检查记录 |
| `stage2_execution_manifest.md` | [source_inventory.json](../results/lc4_spatial_decomposition_round1_20261028_02/source_inventory.json)、`stage2/design/`、[execution.md](../results/lc4_spatial_decomposition_round1_20261028_02/execution.md)、[completion_status.json](../results/lc4_spatial_decomposition_round1_20261028_02/completion_status.json) | 来源、实际划分、执行及完成状态均已存在 |

冻结方法摘要：每侧分别分析原始 w02、w11 和历史归一化差 d；M0 为常数，M1 为截距加 q，M2 为含截距共4参数自然三次样条，M3 仅作趋势加残差的恒等分解。样条结点取训练 q 的 0、1/3、2/3、1 分位数，尾部线性外推。结构回归不裁剪负预测、不再列归一化。

普通 CV 为5次随机五折，种子28601；空间 CV 为按 `(q, bodyId)` 排序的连续五块。每次重复每个细胞恰有一次 OOF 预测，不能把五次重复误当成总共一次。结点和系数只由训练折估计。d 使用固定全侧列总量，相关 CV 是条件分析，不能声称完全归纳的新标本预测。

每侧100次全局整行置换，种子28701，检验整体空间对应；每侧100次五箱内整行置换，种子28801，检验保留粗空间分布后局部对应的作用。两列权重及 d 共同移动，每次按原流程重拟合。它们不是拓扑重连。主要残差指标为 q 上4近邻对称图的 Moran’s I，上尾检验；六个侧别×目标作 BH 校正，最小 Monte Carlo p 为 1/101。

## 4. 已有证据对 FlyNav 的约束

审计五项材料：[变量及来源](../results/lc4_spatial_decomposition_round1_20261028_01/variables_and_sources.md)、[来源清单](../results/lc4_spatial_decomposition_round1_20261028_01/source_inventory.json)、[数值一致性](../results/lc4_spatial_decomposition_round1_20261028_01/data_consistency.csv)、[相关一致性](../results/lc4_spatial_decomposition_round1_20261028_01/spearman_consistency.csv)、[检查记录](../results/lc4_spatial_decomposition_round1_20261028_01/stage1_checks.json)。

这些记录支持126个LC4、左右71/55细胞、867/875柱、K行归一化及历史 q/权重定义一致。左26、右38柱缺直接 viewing vector；保留缺失。缓存中的缺边零不等于已重新确认完整连接组的零连接。

[结构分解报告](../results/lc4_spatial_decomposition_round1_20261028_02/stage4/report.md)中，M1随机CV R²为0.4763–0.7262；M2样本内剩余能量24.34%–42.05%；六项主要正局部残差检验的BH调整p均为0.9208。低维趋势有支持，预定残差检验未获支持；这不证明一切残差结构不存在，也不证明残差无功能。样条在空间边缘外推存在负计数预测，不能直接作为非负工程权重。

历史人工方向任务的 BIO MAE 0.1507，差于 MOMENT 0.1141 和 SMOOTH 0.1217，见[首批报告](../results/spatial_visuomotor_20261028_02/report.md)。新实验要检验独立物理任务，保留这个历史结论。

因此，下一轮的核心应是“低维空间趋势是否已经足够；真实细节是否提供额外信息”。BIO-FULL 是待比较对象，不预设为赢家。结构轮的情形A/B/C与设计稿的 Gate A/B/C 是两套不同命名，不能将“情形A”直接当作所有工程准入条件已通过。

## 5. 实现前需要补齐的设计细节

1. **保留空间特征图。** 投影输入应是 `E_t(u,v)`，不能仅把全图扩张总分广播给所有柱。若所有 LC4 活动相同，列归一化后的两个 DN 读出相同，空间权重差异便无法被检验。
2. **明确固定线性链的作用。** 在没有阈值或时间非线性时，`a_s = W_sᵀ K_s P_s vec(E_t)`，可写成有效柱权重 `K_sᵀ W_s`。这是由设计公式直接得到的数学关系；该实现的贡献应解释为空间加权，不能仅凭多层命名宣称新神经动力学。若加入滤波/阈值，须单独规定并做相称消融。
3. **q 不能独自定义二维相机投影。** 相机坐标、左右方向、柱平面位置、视场和缺失柱策略均需在新协议中明确。工程代用投影只能标为 `engineering_surrogate`，不能写回原始生物元数据。
4. **简化拮抗分数不是选择性保证。** `max(0,E_out−λE_in)` 的响应取决于窗口、候选中心和权重。局部截取的平移也可能产生净外向分量。候选中心必须来自固定网格或图像算法，不能读取障碍物真值；用平移、旋转、收缩、变暗和逼近诊断确认其行为。
5. **区分三个“平滑”概念。** 历史 SMOOTH 是线性拟合后截零、归一化；结构 M2 是无非负约束的自然样条；未来动态平滑读出须单独命名并冻结定义，不能静默替换。
6. **完整定义碰撞标签。** TTC 需要参考运动策略和有限预测时域；预警输入必须截止在预测时刻。最近接近时刻不能替代接触时间。实验B的固定运动标签不能直接当作实验C采取规避动作后的真实结局。
7. **定义公平比较的实际预算。** 四个DN输出及其两个差分不构成六个独立线性信息维度；MOMENT的幅度信息和特征维数也需明确。只规定同一分类器名称，不足以保证相同容量。参数数、可用特征和训练预算应同时记录。

## 6. 本次完成范围

已完成附件阅读、现有阶段产物对齐、必要来源核对和后续规划。没有重解码126份载荷、重拟合、重新置换、生成动态场景或运行机器人；历史检查的PASS保持为历史证据。本次文档校验只检查新增链接、路径及文字一致性。

准确状态为：**Stage 2 的正式职责已由历史产物满足，Stage 3–4 也已完成；本次规划承接静态结果，新的动态功能研究仍待独立协议冻结与明确授权。** 不使用“等待首次执行 Stage 3”的过时结束语。
