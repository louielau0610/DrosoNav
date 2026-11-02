# 稳定性与功能先验：执行交接

2026-11-02。本轮全部训练与独立实验已完成。六足13组各五种子960更新、四足四组各五种子360更新，85拟合/69600完成预算更新。主实验目录`results/coordination_stability_20261102_01`，四足目录`results/quadruped_principle_20261102_01`。最新[完整科研报告](results/coordination_stability_20261102_01/confirmation/interpretation.md)、[四足判断](results/quadruped_principle_20261102_01/confirmation/interpretation.md)。两套确认已打开，后续不得在此批据成绩调参。

实现见[模块索引](../../docs/modules/stability_implementation.md)、[模块原理](../../docs/modules/stability_principles.md)，设计及预定比较见[stability_protocol.md](stability_protocol.md)。旧权重、源码、测试和失败完整保留。两个新增必要检查已经通过，未重复历史审计。

## 六足实际执行入口

工作目录为工程根`C:/Users/86138/Desktop/MaleCNS/malecns_fusion_nav/malecns_fusion_nav`，Python3.12/torch CPU。已有目录不重复init。训练可从完整断点继续；测试目录拒绝覆盖。

```powershell
py -3.12 -m unittest research.dna_steering.test_stability -v
py -3.12 -m research.dna_steering.stability_run init research/dna_steering/results/coordination_stability_20261102_01
py -3.12 -m research.dna_steering.stability_run train research/dna_steering/results/coordination_stability_20261102_01 --updates 720 --workers 6
py -3.12 -m research.dna_steering.stability_analysis development research/dna_steering/results/coordination_stability_20261102_01
py -3.12 -m research.dna_steering.stability_run train research/dna_steering/results/coordination_stability_20261102_01 --updates 960 --workers 4
py -3.12 -m research.dna_steering.stability_run freeze research/dna_steering/results/coordination_stability_20261102_01
py -3.12 -m research.dna_steering.stability_run confirm research/dna_steering/results/coordination_stability_20261102_01
py -3.12 -m research.dna_steering.stability_analysis mechanism research/dna_steering/results/coordination_stability_20261102_01
py -3.12 -m research.dna_steering.stability_analysis report research/dna_steering/results/coordination_stability_20261102_01
py -3.12 -m research.dna_steering.stability_fault_readout research/dna_steering/results/coordination_stability_20261102_01
```

实际先用2进程训练，确认机器20核心后从已保存断点换成6进程。最后排队的large_generic_state利用额外CPU提前分段推进到180/360/480，再由队列从480继续；延长阶段也单独提前完成此组960，队列读取完成状态跳过，没有重复优化。960延长主队列用4进程，适应16GB内存。首次换进程时未保存的尾段工作被丢弃，不计入完成预算；随机小批仅由种子/更新编号决定，恢复不会换采样序列。大训练池在进入对应训练前改为严格嵌套，初始生成物另存。首个梯度小批误选成低需求，完整保留initial_low_demand_diagnosis；正式development_diagnosis改为高需求，四足触发条件始终使用完整开发集，未改变。诊断及四足触发记录对应720预算，不是后来的960。所有过程说明在execution_amendments.json。

六足普通对照中后期仍在改善，因此在六足开测前给全部13组统一增加一次960封顶预算，原720协议及预算权重保留；无按Bio排名或测试成绩选择延长对象。当前initialize默认生成最终960协议；上述先720、诊断、再960顺序可以保留实际时间线。四足固定360未延长。任何固定预算都不是全局最优证明。

## 方法名称

nominal/covered是名义/困难覆盖训练分布；long为150步梯度窗口，其他50；large为360场景，其他90。roles/generic为原169参数招募网络的有/无输入功能符号对照；functional_state/generic_state为完整当前状态161参数人工前馈；functional_memory/generic_memory为同当前状态181参数人工递归；ca为182参数普通局部双输出；no_local同时屏蔽滑移和接触。功能符号对照共享S/P动作解码，检验的是输入与动作效果对齐的先验，不代表完全移除所有动作语义。

所有前馈仍使用共同节律和当前物理状态；“无历史”指没有神经控制器自己的上一活动输入，而不是整个闭环无状态。普通C/A也映射到相同可行动作集合，不能把其全部结构差异归于符号。

## 四足条件性入口

实际已读取development_diagnosis/quadruped_gate.json，预定平均及最差种子开发速度误差均改善，触发并完成四足训练；trigger.json保留720预算条件。以下命令是已执行记录，不能重复init或重新打开确认目录。

```powershell
py -3.12 -m research.dna_steering.stability_run init research/dna_steering/results/quadruped_principle_20261102_01 --legs 4
py -3.12 -m research.dna_steering.stability_run train research/dna_steering/results/quadruped_principle_20261102_01 --updates 360 --workers 4
py -3.12 -m research.dna_steering.stability_feasibility research/dna_steering/results/quadruped_principle_20261102_01
py -3.12 -m research.dna_steering.stability_run freeze research/dna_steering/results/quadruped_principle_20261102_01
py -3.12 -m research.dna_steering.stability_run confirm research/dna_steering/results/quadruped_principle_20261102_01
py -3.12 -m research.dna_steering.stability_analysis report research/dna_steering/results/quadruped_principle_20261102_01
py -3.12 -m research.dna_steering.stability_fault_readout research/dna_steering/results/quadruped_principle_20261102_01
```

四足四方法各五种子、固定360更新，从头训练；同样保存120/360预算内最优模型和独立测试。它是平面形态/接口概念验证，外部保持高度，不模拟Go2、三维平衡或实机。

实际四足结果见[独立确认表](results/quadruped_principle_20261102_01/confirmation/result.md)。故障相对同世界无故障的额外损失由fault_penalties.csv读取，四足为开测后描述分析，posttest_fault_readout_source.py单独保留；未新仿真或改权重。

## 加载模型

```python
from pathlib import Path
import torch
from research.dna_steering.stability_core import InterfacePolicy
root = Path('research/dna_steering/results/coordination_stability_20261102_01')
model = InterfacePolicy('roles', [601], legs=6)
model.load_state_dict(torch.load(root/'models/covered_roles/601/selected.pt', weights_only=True))
model.reset(N)
with torch.no_grad():
    foot_targets = model((global_observation, local_observation))
```

观测为(N,7)/(N,L,5)，输出(N,L)米，活动(N,L,2)。每回合reset一次；不能在回合每步清历史。世界真实隐参数只进入对象，不进入策略。四足换legs=4与对应独立训练权重；不声称零样本权重迁移。

## 科研定位的外部依据

[Yang等，Cell2024](https://www.sciencedirect.com/science/article/pii/S0092867424009620)支持DNa02内侧缩步、DNg13外侧扩步的功能分工，当前工程解码只是其抽象，未复现逐关节生理解剖。[PMTG，CoRL2018](https://research.google/pubs/policies-modulating-trajectory-generators/)已使用策略调制有状态轨迹生成器做四足速度控制，故“原语+状态”本身不是充分创新。[RMA，RSS2021](https://www.roboticsproceedings.org/rss17/p011.html)已有基础策略和适应模块的四足实机结果；本工程没有这种隐动力学辨识模块，不能因使用adaptive一词就声称同等适应能力。本轮可研究的增量应来自严格匹配下的输入功能先验、有限训练与未知动力学证据。
