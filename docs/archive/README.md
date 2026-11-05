# 历史归档

这里保存已完成阶段的结果、运行协议、交接与早期设计。**当前研究状态和下一步只看 [当前主线](../current_mainline.md)。** 历史文档中的“当前”“下一步”保留当时语境。

报告已迁入本目录；源码、模型、校准和实验数据仍在原位置，便于冻结执行层加载和结果追溯。归档不改变实验结论，也不把已打开确认数据重新变成可选参数据。

## 阶段报告

| 阶段 | 研究内容 | 阅读入口 |
|---|---|---|
| Go2 基线 | S/P 从早期平台进入三维 Go2 | [迁移报告](stages/go2_baseline/transfer_report_20261103.md) |
| E0 | 训练目标、预算与基础控制比较 | [结果](stages/e0/e0_results.md) · [解释](stages/e0/e0_interpretation.md) · [实现](stages/e0/e0_implementation.md) · [交接](stages/e0/e0_handoff.md) |
| E1 | 转向响应目标与功能记忆比较 | [结果](stages/e1/e1_results.md) · [交接](stages/e1/e1_handoff.md) |
| E2 | 单腿效能变化、跨腿协调与机制消融 | [结果](stages/e2/e2_results.md) · [交接](stages/e2/e2_handoff.md) |
| E3 | 相位校准、损伤恢复与有限适配 | [最终结果](stages/e3/e3_control_results.md) · [最终交接](stages/e3/e3_control_handoff.md) · [控制协议](stages/e3/e3_control_protocol.md) · [相位结果](stages/e3/e3_phase_results.md) · [早期协议](stages/e3/e3_protocol.md) · [早期交接](stages/e3/e3_handoff.md) · [阶段审查](stages/e3/e3_audit_for_e4.md) |
| E4 | 有限动作预测、历史信息与排序 | [结果](stages/e4/e4_results.md) · [协议](stages/e4/e4_protocol.md) · [交接](stages/e4/e4_handoff.md) |
| E5 | 决策数据重用、协调与连续闭环 | [结果](stages/e5/e5_results.md) · [协议](stages/e5/e5_protocol.md) · [交接](stages/e5/e5_handoff.md) |
| E6 | 冻结执行层、时域对齐与闭环决策 | [结果](stages/e6/e6_results.md) · [协议](stages/e6/e6_protocol.md) · [交接](stages/e6/e6_handoff.md) |
| E7 | 有限控制升级与收尾裁定 | [结果](stages/e7/e7_results.md) · [协议](stages/e7/e7_protocol.md) · [交接](stages/e7/e7_handoff.md) · [收尾任务书](stages/e7/e7_closeout_handoff.md) |

E6 是当前执行器来源；E5 与 E3 仍提供实际运行依赖。E7 已收尾，报告保留其航向、速度和恢复之间的取舍。各阶段方法比较按原报告的任务和对照解释。

## 早期设计与冻结方向

- [时序招募研究设计](temporal_recruitment/temporal_recruitment_research_20261103.md)及[一手文献](temporal_recruitment/temporal_recruitment_sources_20261103.md)：历史机制候选与实验计划。
- [独立偏航解码支线](../../research/dna_steering/side_branch_yaw/REPORT.md)：已完成的隔离研究，源码未合入公共控制。
- [更早冻结方向摘要](frozen_directions.md)：整图导航、视觉、双时间尺度、旧平面平台等，默认不再展开。
- [模块说明索引](../modules/README.md)：定位仍保留的实现与原理文档。

本目录由默认文本搜索排除；需要追溯时可用 `rg --no-ignore <关键词> docs/archive`，或直接打开上方链接。
