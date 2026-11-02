# 五种子复现：实际实现索引

2026-11-02，已完成。入口research/dna_steering/replication_handoff.md；批次results/coordination_replication_20261102_01。50拟合各720更新，552场景/108基础物理情境/27600主回合；另800需求闭环、1600查询和1080急性回合。全程保持Bio架构，追加方法是人工参考或机制消融。

路径前缀均为research/dna_steering/，以下是当前源码行号；冻结副本保留当批实际版本，行号可能不同。

| 定义 | 实际职责 |
|---|---|
| replication_core.py:14 physics、:35 FastPlant、:36 step | 相同水平力学的脚本执行，默认Config常数；非通用可改步长/阻尼/腿数接口 |
| replication_core.py:46 subset、:54 training_worlds、:60 seed_batch、:68 repeat_worlds | 新训练/开发池、每种子独立采样、配对元数据/种子轴展开 |
| replication_core.py:72 primary_worlds | 60基础情境配对四速度/tau条件与两旧分布匹配条件，共360场景 |
| replication_core.py:103 generalization_worlds | 48基础情境的未见任务/连续伺服/持续故障/恢复，共192场景 |
| replication_core.py:142 SeedPolicy、:144 初始化、:170 reset、:174 detach | 种子轴独立权重/状态，十方法架构与消融 |
| replication_core.py:177 net、:184 forward | 种子轴bmm、功能/去符号坐标、完整状态/前馈/C/A输出 |
| replication_core.py:221 clip_gradients、:227 single_weights | 每种子独立裁剪与单拟合权重，不混合种子学习 |
| replication_core.py:231 rollout、:263 metrics | 每种子独立损失、50步截断、故障/恢复与连续误差 |
| replication_run.py:19 save、:23 snapshot、:33 initialize、:53 reach | 协议/版本元数据、阶段源码、新数据池与8个特权可达性样本 |
| replication_run.py:100 train_method、:162 train_job、:166 train | 五策略批量优化，每60更新开发择模/断点，720与必要960规则 |
| replication_run.py:191 load_selected、:198 confirm、:220 main | 逐拟合最优检查点加载、冻结后独立测试、CLI |
| replication_analysis.py:20 diagnostic、:84 acute | 共同参考物理前缀查询/各自闭环，冻结权重急性去历史/局部反馈 |
| replication_analysis.py:105 array、:110 interval、:120 report | 种子×基础世界配对、五主比较99%及次要95%区间、表图 |
| replication_readout.py:9 readout | 查看测试后从已存轨迹汇总足端峰峰行程/原语活动，0新仿真/0训练 |
| test_replication.py:9 ReplicationTests、:10、:24、:38 | 完整状态前馈属性、同力学轨迹/梯度、种子轴与逐种子一致性；三项分别通过 |

初始种子一致性检查覆盖当时八类，补充完整状态前馈属性单项；之后的配对人工模型沿用同一已检查计算路径，并已实际完成五种子训练。检查只是实现一致性，科研结论依据独立测试，未重复历史检查。

模型参数：roles/generic169；roles_ff145；functional_ff/generic_ff169；functional_state/generic_state161；no_local169名义/145有效；局部C/A182；集中C/A756。完整状态前馈增加当前q、vx、参考速度、vy；不是特权动力学真值。全部同C/A动作域，B=.03m。

输入(N,7)/(N,6,5)→(N,6)米。种子轴排列为先种子后世界；单拟合加载SeedPolicy(kind,[seed])，selected.pt仍带长度1种子轴。回合开始reset，回合内保留状态。没有四足或硬件适配器。

initial/selected/last与240/480/720权重逐拟合保存；resume.pt保存方法最终完整Adam状态。不是每个开发检查点都有完整优化器副本。source、training_source、baseline_source、paired_baseline_source、frozen_source及协议补充均保留。

当前initialize元数据已按最终五比较统一，绘图改为显式axis，不影响已冻结结果。frozen_source保持实际运行版本；posttest_readout_source.py另列为事后描述代码。completion.json是当前完成状态，frozen.json是开测前参数记录。

结果未确认稳定的特殊Bio优势；普通有状态C/A接近，历史/反馈只有条件贡献。三维四足只作有上限原则验证建议，尚未执行。对应[原理](replication_principles.md)、[科研判断](../../research/dna_steering/results/coordination_replication_20261102_01/confirmation/interpretation.md)。