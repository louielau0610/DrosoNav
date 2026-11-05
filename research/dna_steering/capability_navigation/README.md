# 运动能力与局部避障研究

**当前裁定：B，有条件继续。** 480 个配对响应分支已完成；下一步从 R0 执行与安全延续边界开始，满足条件后再推进 R1 决策价值和 R2 在线辨识及时性。完整阶段状态以 [当前主线](../../../docs/current_mainline.md)为准。

## 先读报告

[中文交互报告](research_report.html)按论文结构组织背景、方法、预实验结果和后续计划，内嵌响应图、概念动画及 E7 指标对比，并对照 E6 与人工启发式。下载仓库后用浏览器打开即可；正文和内嵌图表可离线阅读，资料链接需保留目录结构。

## 六份研究文件

| 文件 | 解决的问题 |
|---|---|
| [研究裁定](research_decision.md) | 为什么有条件继续，收窄后的科学问题是什么 |
| [研究缺口与文献](research_gap.md) | 24 项机器人工作、6 项生物证据及新颖性判断 |
| [可行性评审](feasibility_review.md) | 冻结执行接口、观测、碰撞与时延需要哪些最小改动 |
| [假设与实验计划](hypothesis_and_experiment.md) | 后续假设、强基线、公平比较、统计和推进条件 |
| [响应预实验结果](pilot_results.md) | 已完成的 480 个分支、实际命令、汇总与原始数据入口 |
| [预实验运行前协议](pilot_protocol.md) | 本轮动作、能力条件、近静止指标和停止边界 |

已完成测量描述不同能力下的运动响应。E6 零速目标的 40 个分支均未满足预登记近静止条件，因此下一轮先确定可用执行边界；障碍决策及在线辨识仍属后续验证。

## 代码与数据

[响应测量](../go2/capability_probe.py)和[描述分析](../go2/capability_analysis.py)复用冻结 E6、E5 与人工启发式；当前结果保留在 `results/response_20261105_01/`。阅读报告无需下载原始轨迹，按需复现见 [复现指南](../../../docs/reproduction.md)。

维护时参考 [模块实现](../../../docs/modules/capability_navigation_implementation.md)与[原理](../../../docs/modules/capability_navigation_principles.md)。E0–E7 的阶段资料统一从 [历史归档](../../../docs/archive/README.md)进入。
