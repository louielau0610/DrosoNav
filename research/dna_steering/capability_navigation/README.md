# 运动能力与避障决策研究入口

2026-11-05，结论为 **B：有条件继续**。广义思想已有充分前人研究；未知突变后的及时辨识仍值得有限检验，本项目尚未证明导航优势。

可视化阅读：[论文结构中文 HTML 报告](research_report.html)，内嵌实验响应图、概念动画和交互式 E7 指标对比；独立小节对照 E6 与人工启发式基线，区分航向优势与故障增量、速度和恢复取舍。离线打开正文无需网络。相对链接需保留仓库目录结构，外部论文链接需联网。报告区分已完成预实验与尚未实施的障碍导航计划。

阅读顺序：

1. [research_decision.md](research_decision.md)：明确裁定、停止意见、下一轮与导师汇报。
2. [research_gap.md](research_gap.md)：24项机器人相关工作与6项生物证据、原始链接及新颖性判断。
3. [feasibility_review.md](feasibility_review.md)：冻结E6/E7接口、碰撞/观测、延迟及最小改动。
4. [hypothesis_and_experiment.md](hypothesis_and_experiment.md)：H1–H3、强基线、公平性、统计与继续条件；均为后续计划。
5. [pilot_results.md](pilot_results.md)：已经完成的480响应分支、完整数据及负结果；[运行前协议](pilot_protocol.md)。

本轮没有导航/视觉实验，没有训练模型，没有打开旧封存确认集。零速目标未建立可靠停车，按预登记边界停止后续障碍比较。原始数据与派生结果仅写入本目录results；E0–E7原模型、轨迹与结果不覆盖。

维护者参考：[实现](../../../docs/modules/capability_navigation_implementation.md)、[原理与结论边界](../../../docs/modules/capability_navigation_principles.md)。源码仅新增[响应测量](../go2/capability_probe.py)与[描述分析](../go2/capability_analysis.py)，不更改冻结执行控制。
