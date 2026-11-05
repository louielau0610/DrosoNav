# Go2 代码与运行入口

本目录提供 S/P 原语的三维 Go2 物理平台、冻结执行器及能力响应测量。当前阶段见 [主线说明](../../../docs/current_mainline.md)，环境和模型下载见 [复现指南](../../../docs/reproduction.md)。

## 当前使用的模块

| 模块 | 职责 |
|---|---|
| `control.py`、`assets/` | 公共解码、逆运动学、低层控制和 MuJoCo 模型 |
| `e6_control.py` | 冻结 E6 `closed_action` 执行器；复用 E5/E3 等模块和模型 |
| `capability_probe.py` | 从相同完整状态分支，测量指令与能力条件下的实际运动 |
| `capability_analysis.py` | 从既有测量表和轨迹生成描述统计、曲线与报告 |
| `run.py`、`replay.py` | 平台基础运行和历史结果重放 |

上层输入为目标航向与目标速度。低层通过 S/P、步态相位和实际状态生成关节力矩；目标没有直接改写机体运动。完整接口见 [能力测量实现](../../../docs/modules/capability_navigation_implementation.md)、[Go2 实现](../../../docs/modules/go2_implementation.md)和[原理](../../../docs/modules/go2_principles.md)。

## 已完成测量与下一步

[响应预实验](../capability_navigation/pilot_results.md)已完成 24 个源状态、480 个分支。原始结果位于 `../capability_navigation/results/response_20261105_01/`，实际命令及运行前边界保留在报告和[协议](../capability_navigation/pilot_protocol.md)中。

R0 尚未实现。现有响应探针是前置测量工具，下一轮需按主线补充持续故障、停止保持或有限时域延续以及全身占据边界，不能直接把旧探针的完成状态当成通过 R0。

现有分析入口会写回派生文件和 `pilot_results.md`。若确需重建分析，在独立副本中显式操作；具体下载与执行方式见复现指南。既有批次不重复启动。

## 历史代码如何使用

E0–E7 的源码仍在本目录，其中部分是当前执行器的导入依赖。各阶段目的、结果和历史命令从 [归档索引](../../../docs/archive/README.md)进入。早期 [控制协议](protocol.md)和[辨识协议](identification_protocol.md)保留原位置，供历史程序读取。

`temporal_*.py` 为早期时序招募研究，`e7_*.py` 为已收尾的控制升级。它们不属于当前任务队列。独立偏航解码支线见 [支线说明](../side_branch_yaw/README.md)。

公共资产完整保留上游模型、来源说明和许可文件，来源为 [MuJoCo Menagerie Go2](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2)。
