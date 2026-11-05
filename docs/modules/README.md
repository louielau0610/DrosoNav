# 模块文档索引

当前研究状态见 [主线说明](../current_mainline.md)，系统关系见 [项目概览](../project_overview.md)。本文按用途定位实现与原理，避免把早期模块说明误作当前工作队列。

## 当前主线与运行依赖

| 模块 | 用途 | 文档 |
|---|---|---|
| 能力响应与局部避障前置研究 | 当前响应测量、分析接口及结论范围 | [实现](capability_navigation_implementation.md) · [原理](capability_navigation_principles.md) |
| Go2 公共平台 | 物理、解码、低层控制与早期平台演进 | [实现](go2_implementation.md) · [原理](go2_principles.md) |
| E6 | 当前冻结执行器与闭环决策 | [实现](e6_implementation.md) · [原理](e6_principles.md) |
| E5 | E6 依赖和保留的速度参照 | [实现](e5_implementation.md) · [原理](e5_principles.md) |
| E3 | 已适配功能干线、相位校准与恢复机制 | [实现](e3_implementation.md) · [原理](e3_principles.md) |

阶段数值、独立确认结果和历史命令统一由 [归档索引](../archive/README.md)访问；模型下载见 [复现指南](../reproduction.md)。

## 已完成或冻结的专项

| 模块 | 状态 | 文档 |
|---|---|---|
| E4 | 已完成有限动作预测研究，公共探针仍被复用 | [实现](e4_implementation.md) · [原理](e4_principles.md) |
| E7 | 有限收尾完成，不继续控制升级 | [实现](e7_implementation.md) · [原理](e7_principles.md) |
| S/P 作用辨识 | 已完成的作用、相位和替代探针 | [实现](sp_identification_implementation.md) · [原理](sp_identification_principles.md) |
| 时序招募 | 早期机制原型，完整架构未作为当前执行器 | [实现](temporal_recruitment_implementation.md) · [原理](temporal_recruitment_principles.md) |
