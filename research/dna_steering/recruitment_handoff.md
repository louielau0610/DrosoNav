# v2.2：实现、实际训练与后续交接

2026-11-02更新：用户授权的第一阶段已完成，最新[执行与科研交接](coordination_handoff.md)、[实际结果](results/coordination_stage1_20261102_01/confirmation/result.md)、[解释](results/coordination_stage1_20261102_01/confirmation/interpretation.md)。公共动作域、独立需求、归一化目标和匹配参考均已实现；225世界2250回合，原语能协调速度需求，慢伺服有条件性高需求覆盖信号。组合相对同规模参考增益区间含零，ID人工速度更好，不主张全面/独有优势。下文为v2.2历史交接，其“下一步执行第一阶段”已完成，不重复执行。

最新五种子阶段也已完成：[replication_handoff](replication_handoff.md)与[科研判断](results/coordination_replication_20261102_01/confirmation/interpretation.md)。50拟合、27600主回合限制了上述两种子信号；目前仅保留功能先验和一般控制记忆的条件性价值，未确认稳定独特Bio优势。四足只建议有上限的仿真原则验证，未执行迁移。

2026-11-01。最新用户授权架构重构和初步训练，已完成最小实现及两轮初测。v1仅设计的安排已被新要求取代；历史文档保留，不再按PID残差方案推进。

先读[设计与计算图](recruitment_design.md)、[最新科研解释](results/primitive_v22_20261101_01/confirmation/interpretation.md)、[下一阶段实验设计](recruitment_experiments.md)。170参数roles_only由任务无关基础幅度、S缩步/P扩步递归群体与相位解码直接产生六腿目标；218参数no_filter保留动态共同神经驱动，是开发精度参考。低层无PID转向底座，平面模型不计算高度/平衡。

## 已完成，不要求重复运行

| 批次 | 实际内容 |
|---|---|
| results/primitive_v21_20261101_01 | 20模型/1200更新，64测试世界/1664回合；10类方法与直接干预 |
| results/primitive_v22_roles_20261101_01 | 新数据roles_only/no_filter，各两种子/60更新 |
| results/primitive_v22_generic_20261101_01 | 同新数据generic_roles，两种子/60更新 |
| results/primitive_v22_20261101_01 | 合并6模型/360更新，64新测试世界/768确认回合 |
| 各批demand_diagnostic | v2.1共224闭环，v2.2共96闭环，各8独立基础世界；无训练 |

v2.1测试前发现原memoryless只去低通，准确改名no_filter并追加真正无历史版本，来源和修正保留。v2.2静态B设计来自其后需求诊断，使用全新训练/开发/测试世界。每批source保存实际代码；v2.2冻结时附带设计仍为v2.1背景版本，最新文档随后更新，不视作预注册。

六项必要检查已分别通过：端点/相位、接触耗散/转向符号、旧完整输出归零、有限梯度、真正无记忆独立性、静态B无任务旁路及两170参数模型可训练。没有重跑Phase 1–3。最后修改当前CLI默认方法和compose任意种子数均值，未改变已训练forward，冻结副本不变。

## 加载已有模型

工程根目录：C:/Users/86138/Desktop/MaleCNS/malecns_fusion_nav/malecns_fusion_nav。Python3.12、torch CPU环境。

```python
from pathlib import Path
import torch
from research.dna_steering.primitive_core import build
root = Path('research/dna_steering/results/primitive_v22_20261101_01')
model = build('roles_only', seed=301)
model.load_state_dict(torch.load(root/'roles_only_301_selected.pt', weights_only=True))
model.reset(batch_size)
with torch.no_grad():
    foot_targets = model((global_observation, local_observation))
```

调用者提供batch_size和观测。全局(N,7)、局部(N,6,5)→(N,6)米；每回合reset，回合内保留递归状态。不兼容旧5维偏航接口，无实机适配器。精度参考加载no_filter对应模型。

## 实际命令记录

以下目录已存在，不要重复创建或覆盖。新研究使用新目录和世界种子。

```powershell
py -3.12 -m research.dna_steering.primitive_run develop research/dna_steering/results/primitive_v22_roles_20261101_01 --updates 60 --methods roles_only no_filter --seed-offset 2000
py -3.12 -m research.dna_steering.primitive_run develop research/dna_steering/results/primitive_v22_generic_20261101_01 --updates 60 --methods generic_roles --seed-offset 2000
py -3.12 -m research.dna_steering.primitive_compose research/dna_steering/results/primitive_v22_roles_20261101_01 research/dna_steering/results/primitive_v22_generic_20261101_01 research/dna_steering/results/primitive_v22_20261101_01
Set-Location research/dna_steering/results/primitive_v22_20261101_01
py -3.12 -m source.primitive_run confirm .
py -3.12 -m source.primitive_probe .
py -3.12 -m source.primitive_attribution .
py -3.12 -m source.primitive_analysis .
```

confirm/probe只能在没有对应输出子目录时执行。report/analysis读取已有数据生成表图，不重训或重新择模。复现历史版本用显式方法，避免CLI默认列表变化。

配方：24训练世界/16开发世界、优化种子301/302、60更新、每次12世界、6s回合、50步截断BPTT、Adam .008、梯度裁剪2。开发按0/20/40/60更新择模，初始/最后/选中权重均保存。训练使用已知可微动力学，不是无模型RL；部署参数冻结，活动随状态变化，不是在线系统辨识。

## 结果与边界

roles_only方向MAE ID/OOD .25873/.28317，同规模generic_roles .55666/.57242，no_filter .23994/.26286。候选有短预算方向学习信号，但速度不占优，且未超过共同驱动版本精度。固定B后速度需求诊断的推进量仍几乎相同，不能宣称动态分配已经学会。

S/P归零保留B仍固定行走，方向任务失败；不能说原语归零必然静止。直接去S/P不等于重训不可替代。v2.1去局部反馈无净收益、额外低通不利，反证保留。

confirmation/result.md与interpretation.md、summary/paired/by_family/by_seed.csv、完整NPZ、训练图和首世界GIF均为实际输出。GIF为平面示意；两种子区间是条件性世界配对描述。failure阈值宽松，不能用1−failure作可靠成功率。机械功代理不是电耗。

## Sol High下一步

执行[后续实验设计](recruitment_experiments.md)第一阶段：公共动作域可达性、独立速度/转向需求、新开发数据上统一归一化目标。然后冻结方案，比较同域C/A人工轨迹、功能坐标参考、接触分配与充分训练网络。QP/MPC、5种子预算曲线、v2.2重训消融和三维迁移目前仅有设计，不报告为已实现。

若原语重分配仍不成立，或匹配人工参考消除收益，收缩论文主张，不追加神经元寻找有利结果。后续代码/接口变化同步设计、实现、原理及交接；历史结果全部保留。
