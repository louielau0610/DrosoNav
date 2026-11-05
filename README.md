# MaleCNS 启发的运动能力与局部避障研究

基于 DNa02/DNg13 功能分工启发的 S/P 运动原语，在三维 Go2 仿真中研究：**未知执行能力变化后，短期身体反馈能否及时改善局部避障决策。**

## 当前阶段

截至 **2026-11-05**，采用冻结的 **E6 `closed_action` 执行层**，保留 E5 `current` 与人工启发式对照。阶段状态以[当前主线](docs/current_mainline.md)为准。

| 工作 | 状态 | 作用 |
|---|---|---|
| 响应预实验 | 已完成 480 个配对分支 | 已获得不同执行能力下的运动响应；E6 零速目标的 40 个分支均未满足预登记近静止条件 |
| R0：执行与安全延续边界 | 下一步，尚未实施 | 界定停车保持或有限时域安全延续的可用范围 |
| R1：能力信息的决策价值 | 等待 R0 条件满足 | 检验能力变化是否改变可行避障动作及任务代价 |
| R2：在线辨识的及时性 | 等待 R1 条件满足 | 比较固定保守模型、简单在线辨识与知情上界 |

研究裁定为 **B：有条件继续**。480 个响应分支属于已完成证据；R0–R2 属于后续计划。E7 已收尾，当前不继续控制器训练。

## 从这里开始

1. [当前主线与推进条件](docs/current_mainline.md)：当前做什么、先满足什么条件。
2. [研究报告入口](research/dna_steering/capability_navigation/README.md)：六份研究文件及[中文交互报告](research/dna_steering/capability_navigation/research_report.html)。
3. [项目概览](docs/project_overview.md)：系统接口、模块职责与冻结执行层依赖。
4. [环境配置与按需复现](docs/reproduction.md)：安装环境、选择模型资产与运行入口。
5. [历史归档](docs/archive/README.md)：E0–E7 阶段报告、早期方案及冻结方向。

## 目录定位

| 路径 | 内容 |
|---|---|
| `research/dna_steering/capability_navigation/` | 当前研究报告、响应预实验及其结果 |
| `research/dna_steering/go2/` | Go2 物理平台、冻结执行器、测量与分析代码 |
| `research/dna_steering/policy.py` | 独立 S/P 网络 |
| `research/dna_steering/results/` | 既有模型、校准与实验数据；保留原路径供加载和追溯 |
| `docs/modules/` | 各模块的实现与原理说明 |
| `docs/archive/` | 历史报告；不承担当前阶段指令 |

首次使用请按[复现指南](docs/reproduction.md)选择所需资产，无需先下载全部历史轨迹。
