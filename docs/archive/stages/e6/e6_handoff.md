# E6最终交接：时域对齐有效，持续可恢复适应仍未建立

> 历史归档：本文保留本阶段的结果、协议与当时计划；当前任务以[当前主线](../../../current_mainline.md)为准。模型、原始数据与命令工作目录保持原位。

2026-11-04。[完整中文报告](e6_results.md)｜[冻结协议与调整记录](e6_protocol.md)｜[实现](../../../modules/e6_implementation.md)｜[原理](../../../modules/e6_principles.md)

## 完成状态与科研裁定

本轮全部运行结束。52,800保存研究分支、48成功拟合决策头、3,296连续回合、200源运行；研究零跌倒。另计针对性验证与成本探针。20最终头确认前冻结，1343301的32基础世界、五种子、七方法健康/受损配对共2,240确认回合完成。**1343301现已打开冻结，不用于新选参。**

时域对齐改善绝对航向，主要是一般跟踪；速度存在明确代价，额外故障误差和恢复退出没有同时解决。效能输入相对当前观测＋上一拍动作，故障航向及额外故障航向五种子均值同向改善；预定主要额外故障区间仍跨零，恢复没有优势。因此不宣称效能无用，也不宣称已成功学会持续可恢复适应。

**主线收敛到功能对齐S/P和简单闭环控制，优先解决航向—速度—恢复的目标取舍。暂停升级当前轻量TER/路由；保留效能的局部故障期信号作机制支线。** 没有完整TER或MaleCNS连接组优越性的证据。

## 最重要的确认数值

| 方法 | 故障航向 | 恢复航向 | 故障速度 | 恢复速度 | 额外故障航向 | 未恢复 |
|---|---:|---:|---:|---:|---:|---:|
| hold_action | 0.680810 | 0.187276 | 0.158844 | 0.061522 | 0.045790 | 6.250% |
| hold_eta | 0.676651 | 0.185720 | 0.158085 | 0.063534 | 0.042094 | 6.250% |
| closed_action | 0.645300 | 0.167091 | 0.170867 | 0.068778 | 0.052626 | 5.625% |
| closed_eta | 0.636432 | 0.168691 | 0.171659 | 0.070695 | 0.044562 | 6.875% |
| E5 current | 0.672469 | 0.185839 | 0.159846 | 0.062602 | 0.046302 | 6.250% |

航向为rad·s、速度为m。closed_action相对hold_action恢复航向收益0.020185，主要99.1667%区间[0.010122,0.031687]；额外故障航向收益-0.006836，区间跨零。closed_eta相对closed_action额外故障航向收益0.008064，主要区间[-0.000427,0.017567]；恢复航向收益-0.001600，区间跨零。不能把较宽松描述区间重新当作主要检验。

工况弱项是反转推进的故障/恢复，以及单次推进的恢复；后者eta未恢复12.5%，action为2.5%。所有种子和工况均在报告及CSV中保留。

## 规范代码和模型加载

独立模块：go2/e6_control.py、e6_train.py、e6_analysis.py、e6_information.py、e6_intervention.py、e6_finalize.py、e6_validate.py。

```python
from pathlib import Path
from research.dna_steering.go2.e6_control import E6Policy

study = Path("research/dna_steering/results/go2_e6_frozen_study_20261104_01")
actor = E6Policy("closed_action", 3601, study)
actor.reset(1)
# raw = actor(obs)  # obs沿用公共Go2的(global[1,7], local[1,4,5])
```

四正式方法hold_action/hold_eta/closed_action/closed_eta；种子3601–3605映射3301–3305干线。20ms观测、100ms重新决策，33既有偏移叠加共同161参数名义干线。部署只读当前观测与上一拍真实自身动作，eta条件另读因果tracker。957分配头参数，action有效861、eta有效957。权重NPZ为mean/std/w1/b1/w2/b2。共享冻结校准与继承低层仍由原E3/E5路径提供，保留其目录。

E6Policy的forced_action、rollout的zero_after_release用于离线分支/因果诊断；后者读取真实解除时刻，**不是部署选项**。速度约束开发模型guard_*仍保留，只完成两个种子，不是已确认最优策略。

## 产物入口

以下相对research/dna_steering/results/。

| 目录 | 内容与状态 |
|---|---|
| go2_e6_e5_diagnosis_20261104_01 | 旧开发轨迹描述诊断，不读取E5确认选参 |
| go2_e6_initial_labels_20261104_01 | 1342101初始8,448配对分支、标签差异 |
| go2_e6_initial_models_20261104_02 | 3601/3602初始8模型 |
| go2_e6_initial_extra_models_20261104_01 | 3603–3605初始12模型 |
| go2_e6_onpolicy_3601_20261104_01、go2_e6_onpolicy_3602_20261104_01 | 1342102/1342103，种子内共享数据 |
| go2_e6_onpolicy_3603_20261104_02至go2_e6_onpolicy_3605_20261104_02 | 1342104–1342106，同预算各8,448分支 |
| go2_e6_aggregated_models_20261104_01、go2_e6_aggregated_extra_models_20261104_01 | 20最终头来源 |
| go2_e6_initial_dev_20261104_02、go2_e6_aggregated_dev_20261104_02 | 相同1342201世界的前后开发，各384回合 |
| go2_e6_guard_models_20261104_01、go2_e6_guard_dev_20261104_01 | 有限速度约束监督、8模型、256回合；停止扩展 |
| go2_e6_information_20261104_01 | 1342204有限克隆状态探针，2,112分支 |
| go2_e6_withdrawal_diagnostic_20261104_01 | 32受损回合、特权解除后零偏移诊断 |
| go2_e6_frozen_study_20261104_01 | 确认前20头、源码、校准、协议与来源 |
| go2_e6_confirmation_20261104_01 | 1343301确认2,240回合、全部轨迹/统计/图 |
| go2_e6_final_analysis_20261104_01 | 完成预算、48拟合台账、信息区间、可行性分支诊断 |
| go2_e6_validation_20261104_01 | E5逐步复现和精确分支重放验证 |

不完整initial_models_01/initial_dev_01保留字段适配失败；aggregated_dev_01与onpolicy_3603/3604/3605的_01保留进程资源失败。不得把它们当成完成结果或重启同目录。未落盘的中断计算成本无法完整恢复。

## 仅重新分析已有结果

以下命令读取已存轨迹和写派生统计，不训练、不运行物理：

```powershell
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e6_analysis analyze --out research/dna_steering/results/go2_e6_confirmation_20261104_01
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e6_analysis plot-case --out research/dna_steering/results/go2_e6_confirmation_20261104_01
```

不要重跑已有collect/fit/evaluate、freeze或facts目录。新实验使用新划分及目录。E0–E5既有模型和失败样本继续保留。本工作区还存在此前E0及文档差异，本轮没有修改或回退它们。

## 下一阶段的有限优先级

1. 在相同S/P与反馈时钟下明确航向、速度、恢复目标的可达取舍，并寻找能保留兼容局部物理空间的简单闭环策略。速度约束教师的局部可行性不等于已学策略保证，不能用任意权重或统计跨零宣称无代价。
2. 若继续效能支线，优先验证有限故障期信号能否在恢复和速度条件下保留；预先定义成功与停止条件。只有联合结果积极，才引入同历史信息的普通递归、合理自适应分配及容量/先验消融。
3. 不再以完整TER、新自由度、更极端故障或更大网络弥补当前证据缺口。现有结果没有唯一排除训练目标、有限监督时域、状态分布和观测条件；也没有证明它们中的一项是唯一原因。

