# 协调第一阶段执行交接

2026-11-02。第一阶段已在`results/coordination_stage1_20261102_01`完成。[结果与图](results/coordination_stage1_20261102_01/confirmation/result.md)、[科研判断](results/coordination_stage1_20261102_01/confirmation/interpretation.md)。方案在[协议](coordination_protocol.md)，调整在该批execution_amendments.md；旧v2.1/v2.2保持原样。主测试已打开，不再调参或增加本批预算。

实际执行：可达性120更新，目标开发240更新，八网络各480/两分配器各240，共4320正式更新；全部网络满足最后60更新改善<3%规则。225独立测试世界/2250回合，另8世界160需求干预回合/160查询。两初始检查和一次脚本化投影运算等价检查通过，未重复历史检查。

原语能分化速度需求；慢伺服联合通过roles100%、generic83.3%、C/A78.9%。组合相对generic增益区间含零，ID人工速度更精确，容差改变影响排名。保留条件性鲁棒先验，收缩独有能力/全面优势；不据弱分配器推广经典控制失败。后续仅建议固定高需求×慢执行器现象的多种子复现，不自动增加神经元或启动三维。

## 已固定的实验合同

后续五种子阶段已执行完成，最新状态见[replication_handoff](replication_handoff.md)。其新数据50拟合/27600主回合限制了这里的两种子结论：旧分布有条件工作表现仍在，但更慢均匀条件和种子变化暴露了不稳定性，尚不支持独特Bio优势。本页仅作第一阶段历史复现记录，不重复运行。

公共B=.03m，原非线性平面六足动力学，所有在线方法只看当前观测。五方向×三速度×三事件先后全因子，接触故障另行抽样。训练90/开发45新世界；末1.5秒方向MAE≤.15rad、速度MAE≤.03m/s作为联合容差。仍报告全回合误差、实际速度、推进和工作代理，不以末段通过代替瞬态质量。

15个方向/速度可达性样本的特权轨迹优化120更新后全部满足容差，不代表全物理域或OOD可达。两目标×两策略家族各60更新，开发均值normalized11.81744优于legacy12.23566，统一normalized已冻结。该目标的方向尺度.15rad，速度/横向尺度.03m/s，是工程选择。

roles/generic各169可训练参数；普通局部C/A182，集中C/A756，接触分配4个外层增益。分配器采用标称模型、12次投影梯度，实际接触仍非线性，不是精确QP或MPC。其两个初始种子标签是相同初始化的确定性重复，不增加独立优化种子证据。

四类网络各两个种子，初始240更新，根据最后60更新开发改善>3%共同延长到480/960；若到960仍改善则注明未达平台。分配器保留240更新，作为受限参考，不用它落后支持生物优势。此预算调整在测试前公开，见execution_amendments.md。五种子、v2.2结构重训消融和三维迁移不在本批。

## 命令与已有输出

加载模型（调用者提供N与当前观测g/l，形状(N,7)/(N,6,5)）：

```python
from pathlib import Path
import torch
from research.dna_steering.coordination_core import build
root = Path('research/dna_steering/results/coordination_stage1_20261102_01')
model = build('roles', seed=401)
model.load_state_dict(torch.load(root/'comparison/roles_401/selected.pt', weights_only=True))
model.reset(N)
with torch.no_grad():
    foot_targets = model((g, l))
```

输出(N,6)米单位足端目标；每回合开始reset，回合内保留历史。其他方法名为generic、ca、central、allocation。

工程根目录C:/Users/86138/Desktop/MaleCNS/malecns_fusion_nav/malecns_fusion_nav，Python3.12/torch CPU。历史目录不覆盖；已有阶段不重复运行。

```powershell
py -3.12 -m unittest research.dna_steering.test_coordination -v
py -3.12 -m research.dna_steering.coordination_run init research/dna_steering/results/coordination_stage1_20261102_01
```

已从该批初始source运行可达性；后续工作源码按阶段保存development_source、comparison_source及continuation目录：

```powershell
Set-Location research/dna_steering/results/coordination_stage1_20261102_01
py -3.12 -m source.coordination_run reach . --updates 120
```

工程根目录的新数据目标选择和比较入口：

```powershell
py -3.12 -m research.dna_steering.coordination_run pilot research/dna_steering/results/coordination_stage1_20261102_01
py -3.12 -m research.dna_steering.coordination_run train research/dna_steering/results/coordination_stage1_20261102_01 --updates 240
py -3.12 -m research.dna_steering.coordination_run train research/dna_steering/results/coordination_stage1_20261102_01 --updates 480
```

训练同一模型续训时使用相同目录与更大updates；已保存初始/开发选中/续训状态，续训前归档前一预算权重和优化器状态。不重新初始化冒充继续学习。具体最终预算读取JSON；不要自动在已有测试打开后再调预算、目标或模型。

最终源码另存frozen_source；已按以下顺序执行，子目录已存在，不重开测试/诊断：

```powershell
Set-Location research/dna_steering/results/coordination_stage1_20261102_01
py -3.12 -m frozen_source.coordination_analysis diagnostic .
py -3.12 -m frozen_source.coordination_run confirm .
py -3.12 -m frozen_source.coordination_analysis report .
py -3.12 -m frozen_source.coordination_analysis equivalence .
```

diagnostic匹配各模型内部同一前缀，跨模型前缀不同；equivalence重放预定首个非零方向世界/首种子，仅作一次实现一致性检查，不当独立训练。report仅读已有数据。观察主测试后，coordination_sensitivity汇总.02/.03/.04速度容差，明确标为探索性，未新仿真；副本posttest_sensitivity_source.py。

confirmation含result/interpretation、metrics/summary/by_seed/by_speed/by_timing/by_target/paired、全部NPZ和coordination_results.png；需求干预单列。C/A重表达目标/身体状态差约4.1e−8m/3.0e−7，符合浮点误差。各源码快照与历史结果不覆盖。

## 结果解释

ordinary C/A与S/P属于同一动作域；单纯代数改写等价不是新的经验发现。更关键的是充分训练的普通网络是否达到同样任务水平，以及功能坐标是否在明确预算/样本条件下留下可复现增量。

同状态查询只说明网络如何改变动作；一步接触力矩分解只说明该状态的机械效应。必须结合成对闭环实际速度和方向，才能讨论有效重分配。若人工参考消除收益，应明确收缩论文主张，不追加神经元模块。

所有数据为合成模型输出；训练使用真实仿真梯度，部署无参数辨识。两优化种子只支持有限描述统计，平面模型不支持三维平衡或实机泛化结论。详细模块入口见[实现](../../docs/modules/coordination_implementation.md)和[原理](../../docs/modules/coordination_principles.md)。
