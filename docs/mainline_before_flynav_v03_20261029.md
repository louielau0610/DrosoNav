# 当前唯一主线：FlyNav LC4 + LPLC2 双通路

当前完成状态（2026-10-29）：用户本次完整LPLC2-inspired v0.2任务已完成，见[正式报告](../results/flynav_lplc2_v02_20261029_01/report.md)、[设计](../research/flynav_v01/v02_design.md)及[协议](../research/flynav_v01/v02_protocol.md)。700组/1400视频、3种子、18模型/消融、3有效性视图和旧测试参考。L2−L0 AP=+.0605（四主比较98.75%区间[+.0160,+.1019]）；人工空间模型更强（AP=.9467 vs .8489）；LC4融合有增量但MOMENT融合更高。未明确支持反向抑制或分支整合的独立收益，方向对应有描述性消融证据，80ms滤波降低本批表现。保留全部结果，不追加调参追求阳性。暂不建议直接进入机制验证机器人闭环；本轮交付到报告结束。以下“本轮仅碰撞测试”为上一任务历史状态。

本轮最新状态（2026-10-29）：用户限定“只进行动态碰撞测试”，已按[冻结协议](../research/flynav_v01/collision_protocol.md)完成320条物理仿真视频、128条独立测试，[结果](../results/flynav_collision_20261029_01/report.md)。BIO AP=.8514，MOMENT=.8757，MASK-only=.9333；未证明真实权重或低复杂度优势，可用性模式造成重要归因限制。6项新增检查通过，正式批只跑一次；本轮到报告结束，未开展真实LPLC2机制研究或机器人闭环。研究问题统一为：果蝇视觉神经回路中的局部空间计算和抑制机制，是否能够以更低的模型复杂度，更准确地识别复杂动态环境中的真实碰撞威胁？下述“下一步冻结P1”属于本批之前的历史状态。

最新审计（2026-10-29）：[规划遵循与 FlyDrones/DOOMFLY 参考分析](flynav_audit_flydrones_20261029.md)已完成。当前为共同视频驱动的特征原型，尚无独立碰撞或机器人行为证据；P3 为部分完成。继续先冻结 P1 物理任务协议，保留已知缺失混淆及简单替代对照。真实 LPLC2 局部抑制组织是 future work 候选，尚未验证或实现。本次仅更新文档，未重跑实验。

最新进展（2026-10-29）：已接通[共同图像输入与工程柱投影](../research/flynav_v01/shared_video_design.md)，两通路共享图像估计光流。7项新增测试通过，8序列/24帧对/312特征见[图像诊断](../results/flynav_shared_video_20261029_01/report.md)。变暗/低纹理标未知，平移/旋转正偏差及半侧缺失混淆保留。下一步是独立物理任务协议，不再是接入共同视频；下面的“下一步为共同视觉输入”保留为上一阶段记录。

2026-10-29用户进一步明确推进LC4+LPLC2双通路设计，并将future work目标设为检验真实连接结构中简单人工模型难以充分替代、且改善机器人行为的机制。[双通路核心](../research/flynav_v01/README.md)已实现真实LC4核/DN读出、工程LPLC2径向拮抗、四类LC4基线及分支消融；10项测试通过，6种合成运动诊断见[报告](../results/flynav_dual_path_core_20261029_01/report.md)。半侧可见平移的正响应作为限制保留。下一步为共同视觉输入与工程投影，再接独立物理任务；目前未训练或开展闭环。

[设计对齐](flynav_v01_design_review.md)保存首次接入时的状态；[执行计划](flynav_v01_execution_plan.md)已更新。下述2026-10-28记录为已完成静态轮的历史结论，不重跑。

状态日期：2026-10-28。用户明确要求直接转向新主线，推进研究；实验方案由用户交给 Sol High 实施。随后提供了本地 natverse/malecns 源码包。

**已完成静态轮的问题：真实LC4→DN权重中，简单空间梯度能解释哪些组织，去趋势后是否还有稳定的非随机结构？该轮只研究结构，不研究功能迁移。**

## 第一轮后续研究：阶段0–4完成

[空间权重分解](../research/lc4_spatial_decomposition_round1/README.md)已完成，见[正式报告](../results/lc4_spatial_decomposition_round1_20261028_02/stage4/report.md)、[冻结方案](../results/lc4_spatial_decomposition_round1_20261028_02/stage2/protocol.md)和[逐细胞分解](../results/lc4_spatial_decomposition_round1_20261028_02/stage4/decomposition.csv)。最新“继续推进直到4项都完成”授权连续2–4，仍按检查、冻结、执行、验证推进。

阶段0–1全部PASS，身份、真实核、q、权重及六个相关一致；[前期审计](../results/lc4_spatial_decomposition_round1_20261028_01/stage01_audit_report.md)保留当时状态。阶段2固定M0/M1/4参数样条M2与M3分解，阶段3完成五次随机五折、一次空间五块、每侧100全局+100箱内对应置换。

M1样本内R²=.5094–.7480，普通CV=.4763–.7262。M2剩余能量24.34%–42.05%，主要正局部残差BH p六项均.9208。双侧支持梯度，无主要残差证据；样条收益不统一、空间外推受限，M1亦有负计数预测，全部保留。总体A、附C警示、未满足B，不证明无其他结构或有迁移功能。

本静态轮结束；未重跑旧B，未生成动态碰撞、训练视觉或启动机器人。[下一轮接口](../results/lc4_spatial_decomposition_round1_20261028_02/stage4/next_round_interface.md)仅定义未来空间矩匹配反事实假设，须独立方案和授权。原始数据、历史首批报告和控制器保持原样。下列为首批完成记录。

## 当前执行入口

- [新研究入口](../research/spatial_visuomotor_20261028/README.md)
- [证据与研究判断](../research/spatial_visuomotor_20261028/research_basis.md)
- [第一批实验方案](../research/spatial_visuomotor_20261028/experiment_plan.md)
- [可直接交给 Sol High 的任务](../research/spatial_visuomotor_20261028/sol_high_handoff.md)
- [实现记录](../research/spatial_visuomotor_20261028/implementation.md)与[研究原则](../research/spatial_visuomotor_20261028/principles.md)

## 本轮已经做了什么

已核对 2023 年 LC4—DN 空间梯度论文、2026 年 MaleCNS 视觉通路资源与作者代码；已检查用户的 `C:/Users/86138/Desktop/MaleCNS/malecns-master`，它是 0.4.2.9000 版 R 访问工具源码，附带表面和地标，不是完整逐突触库。

已对现有子图完成只读描述分析：126 个 LC4（左 71、右 55），双侧 DNp01、DNp02、DNp04、DNp11。LC4 对 DNp02/DNp11 的权重 Spearman 相关为左 −0.6534、右 −0.7304。输入没有独立视野坐标，所以这不是已经验证的空间梯度或行为收益。

已保存作者 visualpathways 的七个方法参考文件，保留许可证和来源。未运行作者全脑管线。

## 接下来做什么

第一批 A1/A2/B 已完整完成，见[正式报告](../results/spatial_visuomotor_20261028_02/report.md)与[执行记录](../results/spatial_visuomotor_20261028_02/execution.md)。没有扩大到闭环、硬件或完整网络训练。

已用官方 v1.0 公开 `body_post` 关系索引取得全部 126 个 LC4 输入，逐细胞完整输入数和官方身份注释均与缓存一致。双侧 LO 输入共 277,290 个位点，柱标签覆盖均为 100%。没有再次匿名访问 neuPrint、下载全库或重新查询输出权重。

作者 `artxz/eyemap-archive` 的 MaleCNS 双侧表补齐独立定向依据。正式 q 是以解剖格点中央子午线为零的归一化前后坐标，不是实测视觉角度；没有为缺少观看向量的外围柱伪造角度。H1 得到同标本内支持：q 与归一化权重差的 Spearman 相关为 L +0.8004、R +0.8890。

正式 B 仅生成一次留出，1,024 个独立基础刺激、186,368 个确定性读出，全部 13 模型保留。主要条带 MAE：BIO 0.1507、MOMENT 0.1141、SMOOTH 0.1217、RIDGE 0.2214、P均值 0.4054。BIO−P均值 −0.2547，探索性 95% 区间 [−0.2666,−0.2424]，支持 H2 的空间对应作用；BIO−MOMENT +0.0366、BIO−SMOOTH +0.0290，两区间均在零以上，H3 不获支持。完整输入 BIO 对 MOMENT 的 MAE 增量亦超过 0.02。**当前不建议推进 BIO 闭环，不追加参数或任务寻找胜出。** DNp02/DNp11 仍按前后姿态/逃逸讨论，不改名为左右转向神经元。先前 `_01` 未就绪记录保留为当时状态。

## 历史结果与边界

- LPLC1 作为当前主线停止，不启动旧接口修正或下一次横穿验证。既有[小试](../research/lplc1_mechanism_pilot_20261028/report.md)与[诊断](../research/lplc1_mechanism_pilot_20261028/interface_diagnosis_20261028/report.md)保持原样；停止投入不等于证明生物机制无效。
- 可学习拓扑与损伤适应、T1F 退化、V1 能力面板以及 PFL3/PFN 等结果保留，不重新调参。切换前的完整状态见[历史主线快照](mainline_before_spatial_20261028.md)与[冻结路线](frozen_routes.md)。
- [能力、独立贡献、结构优势的区分](independent_function_reorientation.md)仍适用。新的局部问题不以某个固定 LIF 的原生发放作为项目门槛。
- 新的空间对应置换不称为严格拓扑重连；单标本结构描述不当作跨动物复现。
- 不在第一批自动开展闭环机器人、全脑训练、触觉/风感或完整 VNC 建模。
