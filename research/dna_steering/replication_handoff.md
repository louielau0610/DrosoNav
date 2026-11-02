# 五种子复现：实际执行与研究交接

2026-11-02，已完成。批次`results/coordination_replication_20261102_01`。[科研判断](results/coordination_replication_20261102_01/confirmation/interpretation.md)、[完整表图](results/coordination_replication_20261102_01/confirmation/result.md)、[四足判断](quadruped_transfer.md)。本批测试已打开，后续研究使用新数据，不在本批继续调参。

模块[实现索引](../../docs/modules/replication_implementation.md)与[原理边界](../../docs/modules/replication_principles.md)已同步；completion.json记录实验完成，frozen.json保留开测前快照含义。

## 本轮实际内容

保持六足S/P原语架构和B=.03m，五种子501–505各自初始化/采样。十方法：roles、generic、roles_ff、functional_ff、generic_ff、no_local、ca、central、functional_state、generic_state；50拟合各720更新，36000逐拟合更新/7200种子批量优化调用，540000训练回合重复同90基础世界。90开发世界、统一损失/学习率/开发择模，全部达到预定停止规则，未扩展960。

独立确认552配对场景、108基础物理情境、27600完整回合；另8新世界1600查询/800闭环。急性去历史/反馈1080回合复用主场景，不增加独立情境。8个特权可达性样本找到可行轨迹，不是公平在线基线或全参数域证明。全部数据都是实际执行的合成平面输出，无四足/实机结果。

两项力学/独立种子数值检查与一项完整状态前馈属性检查分别通过。检查支持实现一致性，不证明生物解释。没有重跑历史Phase1–3或旧已打开测试。

## 如何理解结果

统一tau=.085、目标.18m/s：roles平均61.3%，种子范围11.7–100%，generic28.0%、C/A48.7%；roles−generic的99%区间含零，不能宣称五种子稳定优势。匹配上一阶段每腿tau.065–.09：roles89.7%，最低80%，C/A85%，generic64.7%，相对generic区间仍含零。

roles比完整状态人工前馈的统一慢通过率高46个百分点，99%区间[15.0,84.3]；但等参数功能前馈的比较不清楚，人工有状态C/A接近完整结构。支持一般动态记忆的条件性价值，尚不支持特定生物招募不可替代。

持续故障期间roles23.75%、重训去局部反馈22.92%，接触特异补偿未确认；急性删除导致退化不能替代重训结果。完整状态功能前馈在五个种子中都更早学会名义任务（探索性开发95%阈值平均168对去符号324更新），说明功能先验仍有学习效率价值。完整结论含容差敏感性、种子分布与解释限制。

## 源码与协议时间线

- source/training_source保存初始八方法与实际训练代码。
- baseline_source保存完整状态前馈补充；paired_baseline_source保存其配对去符号版本。
- 原protocol.json和三份protocol_amendment*.json均保留；最终是十方法、六主因子/分布场景加四泛化场景、五项主比较99%区间。补充都发生在独立测试生成前。
- initial_eight_frozen.json与initial_eight_training_status.json是先完成八方法时的中间记录；最终frozen.json包含全部50拟合。
- frozen_source保存实际确认代码及最终分析方案；未覆盖。
- posttest_readout_source.py只从已存轨迹汇总足端目标/实际行程，明确为事后描述，不新训练/新仿真。

当前工作源码的initialize元数据已按最终五比较统一，绘图改为显式axis参数；没有改已冻结模型、测试或统计。复核当批实际逻辑用frozen_source。root源码与冻结副本有这种记录层差异，不把后写代码伪装为开测前版本。

## 加载现有模型

工程根目录C:/Users/86138/Desktop/MaleCNS/malecns_fusion_nav/malecns_fusion_nav，Python3.12/torch CPU。

```python
from pathlib import Path
import torch
from research.dna_steering.replication_core import SeedPolicy
root = Path('research/dna_steering/results/coordination_replication_20261102_01')
model = SeedPolicy('roles', [501])
model.load_state_dict(torch.load(root/'models/roles/501/selected.pt', weights_only=True))
model.reset(N)
with torch.no_grad():
    foot_targets = model((global_observation, local_observation))
```

调用者提供N及(N,7)/(N,6,5)观测，输出(N,6)米。单拟合权重保留长度1种子轴；回合开始reset，回合内维持状态。其余方法替换名称和路径。没有四足接口或实机适配器。

每拟合保存initial、selected、last和240/480/720权重；每方法resume.pt保存最终完整Adam断点/历史/最佳分数。不是每个开发检查点都保存了完整优化器。模型/数据/失败和曲线均保留。

## 已执行的入口

以下为本批记录，已有目录不重复创建。固定种子重跑只能算复现，不能算新独立实验。

```powershell
py -3.12 -m research.dna_steering.replication_run init research/dna_steering/results/coordination_replication_20261102_01
py -3.12 -m research.dna_steering.replication_run reach research/dna_steering/results/coordination_replication_20261102_01 --updates 120
py -3.12 -m research.dna_steering.replication_run train research/dna_steering/results/coordination_replication_20261102_01 --updates 720 --workers 2
```

实际先训练roles60更新检验执行吞吐，随后从该断点继续；初始八方法共用两工作进程，两个补充方法各在独立进程执行相同720预算，最后只合并元数据，没有重复优化已完成模型。所有种子批量计算保持学习独立。

最终冻结副本下已执行（本批子目录均已存在）：

```powershell
py -3.12 -m frozen_source.replication_run confirm .
py -3.12 -m frozen_source.replication_analysis diagnostic .
py -3.12 -m frozen_source.replication_analysis acute .
py -3.12 -m frozen_source.replication_analysis report .
```

这些命令的工作目录是本批结果目录。报告/事后读出只读已有轨迹，不重训或重新选择模型。所有主要/次要结果均在confirmation，急性与查询另列。

## 后续研究范围

当前有条件进入小规模四足仿真原则验证，暂缓直接权重迁移、实机投入和以Bio普遍优势为前提的大规模训练。保留完整原语、有状态C/A、完整状态功能/去符号前馈为同等候选，优先检验学习效率、未知执行器工作点和故障期间表现。

不要通过新增神经元、挑最好的训练种子或事后换容差来保住主张。若资源有限，先理解当前种子/工作点敏感性更有信息价值。任何新研究都要显式更新生成种子和协议；仅换目录不会让245301等旧已开场景变成独立数据。完整MPC、三维四足和实机仍未实施。
