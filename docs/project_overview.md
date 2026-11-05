# 项目概览

本项目以 DNa02/DNg13 功能分工启发的 S/P 原语为运动接口，在自由基座、12 关节和接触动力学的三维 MuJoCo Go2 仿真中研究执行能力与局部避障决策。研究阶段、已完成事实和下一步条件统一见[当前主线](current_mainline.md)；本文只说明系统、模块与依赖。

## 系统与接口

当前执行器为冻结的 E6 `closed_action`，E5 `current` 与人工启发式保留为对照。上层输入为**世界坐标系目标航向**与**机体前向目标速度**，不是直接指定身体运动结果。目标航向阶跃需通过实际转向实现，零速目标也需通过运动中测量才能认定为停止接口。

| 环节 | 输入与职责 | 输出 |
|---|---|---|
| 上层任务接口 | 目标航向、目标速度及其持续时间 | 共同指令序列 |
| 冻结控制器 | 本体观测、控制器历史与任务指令 | 四条腿的 S/P 功能活动，形状为 `[4, 2]` |
| 公共解码 | 活动滤波、足端轨迹生成与解析逆运动学 | 关节目标 |
| 公共低层 | 比例—微分控制、重力与公共姿态支持、力矩滤波 | 电机力矩 |
| 三维物理 | 自由基座、关节与地面接触演化 | 身体运动、关节状态与接触反馈 |

目标只进入高层控制，不通过直接改写机体速度或施加目标航向外力实现。当前公共执行链包含 80 毫秒活动低通和 8 毫秒力矩滤波；这些动态是能力测量与预测时域的一部分。

| 更新环节 | 当前频率 |
|---|---:|
| 观测与原始控制输出 | 50 赫兹 |
| E6 候选决策 | 10 赫兹 |
| 低层控制 | 100 赫兹 |
| MuJoCo 物理步进 | 500 赫兹 |

接口细节见[能力测量实现](modules/capability_navigation_implementation.md)、[能力测量原理](modules/capability_navigation_principles.md)及[Go2 控制实现](modules/go2_implementation.md)。

## 执行能力变化如何进入系统

当前响应预实验通过环境侧改变特定腿的 S/P 功能映射，比较同一指令在不同执行能力下的实际运动。故障标签和真实映射参数属于评价信息；在线方法应从允许使用的本体观测及动作历史中获取证据。

这一操作表示执行通道效能退化。历史代码中的 `brake_loss` 名称对应 S 通道缩放，也会影响步幅和推进；不能仅凭名称将其解释为独立机械制动器失效。当前预实验也不等同于整条腿全部电机失去行动能力。

配对响应从相同完整状态分支，需同时保持物理状态、步态相位、滤波状态、力状态、控制器记忆及时间／随机状态一致。测得的响应差异再由 R0–R2 分别检验执行范围、决策价值与及时性。

## 模块职责

下表中的路径以仓库根目录为起点。

| 路径 | 职责与使用方式 |
|---|---|
| `research/dna_steering/capability_navigation/` | 当前研究裁定、文献与生物证据、可行性、实验计划、响应预实验及中文交互报告 |
| `research/dna_steering/go2/capability_probe.py` | 冻结控制器的配对运动响应测量 |
| `research/dna_steering/go2/capability_analysis.py` | 响应结果的描述分析 |
| `research/dna_steering/policy.py`、`statistics.py` | 独立 S/P 网络与配对统计工具 |
| `research/dna_steering/go2/control.py`、`run.py`、`assets/` | Go2 物理平台、公共解码、低层控制与模型资产 |
| `research/dna_steering/go2/e6_control.py` | 当前冻结执行器入口；复用既有模型及下层模块 |
| `research/dna_steering/go2/e0_*.py` 至 `e7_*.py` | 已完成阶段的训练、测量与评价代码；其中部分仍是当前执行器依赖 |
| `research/dna_steering/go2/identification*.py`、`temporal_*.py` | 既有辨识探针、机制候选与有限实验 |
| `research/dna_steering/side_branch_yaw/` | 隔离的解码研究支线，未合入主线公共控制 |
| `docs/modules/` | 各模块的实现、原理和结论适用范围 |
| `docs/archive/` | 历史阶段报告、当时的协议与交接；通过归档索引按需追溯 |

## 冻结执行层与资产依赖

E6 执行器复用 E5、E3、E2 的模型或控制模块，并使用 E3 的相位校准。因此，历史阶段结束不意味着其代码和模型可以一并删除。当前整理将历史报告归档，同时保留加载器、配置、模型、校准与原始结果的既有路径。

关键校准位于 `research/dna_steering/results/go2_e3_phase_calibration_20261104_01/calibration.json`。所需模型、环境安装与运行方式统一由[复现指南](reproduction.md)说明；优先按需获取主线资产，不要求下载全部历史轨迹。

调用关系和控制细节可继续阅读 [E6 实现](modules/e6_implementation.md)、[E6 原理](modules/e6_principles.md)与 [Go2 运行说明](../research/dna_steering/go2/README.md)。

## 数据与证据组织

| 位置 | 内容 | 维护原则 |
|---|---|---|
| `research/dna_steering/capability_navigation/results/response_20261105_01/` | 已完成的 480 个响应分支与派生结果 | 作为当前能力测量证据，保留运行前协议和失败情况 |
| `research/dna_steering/results/` | 既有模型、校准、开发与确认结果、轨迹 | 保留运行依赖与可追溯性；通过报告定位具体批次 |
| `docs/archive/stages/` | Go2 基线及 E0–E7 历史报告 | 保留原文件名与阶段语境，不作为当前任务队列 |
| `docs/archive/temporal_recruitment/` | 早期时序招募方案与一手文献 | 供机制研究按需参考 |

已打开的确认数据不用于新调参；新实验独立组织开发与确认数据。普通递归、功能池化、人工参考和二次规划等对照仍承担检验机制价值的作用，不能因阶段归档或结果优劣而删除。

默认代码搜索通过 `.ignore` 跳过大量原始结果；它不影响 Git 跟踪、模型加载或直接读取。确需数据检索时，使用 `rg --no-ignore` 并限定具体批次路径。

## 阅读与维护

当前事实优先读取[预实验结果](../research/dna_steering/capability_navigation/pilot_results.md)，研究判断读取[研究裁定](../research/dna_steering/capability_navigation/research_decision.md)，后续验证读取[假设与实验计划](../research/dna_steering/capability_navigation/hypothesis_and_experiment.md)。历史数值与各阶段方法比较统一从[归档索引](archive/README.md)进入。

后续若改变执行接口、公共解码或数据契约，同步更新本文及对应模块文档；若改变研究阶段或推进条件，更新[当前主线](current_mainline.md)。
