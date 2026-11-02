# 协调第一阶段：实际实现索引

2026-11-02，第一阶段完成。新模块沿用primitive_core的接触力学与观测，历史权重/结果保留。[实际结果](../../research/dna_steering/results/coordination_stage1_20261102_01/confirmation/result.md)、[科研解释](../../research/dna_steering/results/coordination_stage1_20261102_01/confirmation/interpretation.md)、[交接](../../research/dna_steering/coordination_handoff.md)。

下列路径前缀为research/dna_steering/，行号对应当前源码。source/development_source/comparison_source/continuation_480_source/frozen_source分别保留阶段代码；测试后敏感性脚本另存，不冒充事前分析。

| 定义位置 | 实际职责 |
|---|---|
| coordination_core.py:14 projected_allocation | 相同12步盒约束投影运算的脚本执行；动作及增益梯度对照通过 |
| coordination_core.py:26 worlds、:60 subset | 五方向×三速度×三时序、独立支撑故障、ID/单因素/组合OOD；子批保留任务标签 |
| coordination_core.py:66 LocalCA、:68 初始化、:75 reset、:78 detach、:81 forward | 局部/集中人工C/A网络，同可达域与递归动作历史 |
| coordination_core.py:98 Allocation、:104 初始化、:109 reset、:113 detach、:116 forward | 四外层增益、标称模型、12次投影的近似接触分配；不是精确QP/MPC |
| coordination_core.py:140 TrajectoryOracle、:142 初始化、:147 reset、:150 detach、:153 forward | 31时间结点特权轨迹，仅作采样可达性证明 |
| coordination_core.py:163 build、:174 rollout、:211 metrics | 公共B=.03、梯度训练/闭环记录、末段联合与全回合指标 |
| coordination_run.py:19 save、:23 initialize、:38 reach | 协议/初始快照、独立目录、实际可达性优化 |
| coordination_run.py:85 evaluate、:93 fit | 统一开发择模、初始/选中/最后状态、断点续训与前一预算归档 |
| coordination_run.py:142 fit_job、:147 snapshot | 独立工作进程与阶段实际源码快照 |
| coordination_run.py:155 pilot、:175 train | 两目标新开发选择、相同网络预算及开发停止规则；分配器240档受限参考 |
| coordination_run.py:212 confirm、:239 main | 冻结后一次独立测试、结果/完整轨迹、CLI |
| coordination_analysis.py:17 AsCA、:19 初始化、:23 reset、:26 forward | 同拟合权重普通功能坐标重表达，不新增拟合实例 |
| coordination_analysis.py:34 diagnostic、:109 equivalence、:131 report | 新8世界同前缀需求查询/闭环，预定单世界重放，表图/配对描述统计 |
| coordination_sensitivity.py:7 sensitivity | 查看测试后对已存指标做.02/.03/.04容差及分位数分析，明确为探索性，不新仿真 |
| test_coordination.py:9 CoordinationTests、:10、:28、:41 | 脚本化运算等价、公共动作域/固定B、交叉任务/全部新策略有限梯度；三项分别通过 |

全局(N,7)、局部(N,6,5)→(N,6)米单位足端目标。公共B=.03m、扩步系数.04m；角色网络有170总参数/169可训练参数，普通局部C/A182、集中756、分配器4。没有隐藏PID航向支路或实机适配器。

训练使用已知可微仿真梯度，部署权重冻结；不是无模型RL或在线动力学参数辨识。标称分配器不读世界真实物理参数/未来事件，轨迹oracle明确具有特权信息。

本批可达性120更新、目标开发240更新、正式4320更新；225独立测试世界2250回合，另8世界160需求回合/160查询。八网络均训练480并满足开发改善规则，分配器两确定性重复各240。所有失败、240预算状态、最终模型、源码与曲线保留。性能主张限于条件性鲁棒先验；详见[原理](coordination_principles.md)。