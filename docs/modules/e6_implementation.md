# E6实现索引

科学问题、划分和预算见[协议](../../research/dna_steering/e6_protocol.md)。所有新物理及模型位于research/dna_steering/results/go2_e6_*；旧E0–E5源文件、权重和物理低层不改。

| 入口（相对项目根目录） | 职责 |
|---|---|
| research/dna_steering/go2/e6_control.py:17 features | 当前观测、上一拍自身动作及屏蔽/开放的8维因果效能，分配43输入 |
| research/dna_steering/go2/e6_control.py:23 E6Policy | 12单元决策头、100ms重新决策及真实命令tracker更新；保留E5 current复现模式 |
| research/dna_steering/go2/e6_control.py:25 E6Policy.__init__ | 固定干线种子映射、决策头载入及信息条件 |
| research/dna_steering/go2/e6_control.py:35 E6Policy.reset | 重置自身命令、外部tracker及计时状态 |
| research/dna_steering/go2/e6_control.py:41 E6Policy.__call__ | 20ms反馈、100ms动作决策及仅用于离线分支的候选干预 |
| research/dna_steering/go2/e6_control.py:66 actor_for | 新策略及冻结E5参照构造 |
| research/dna_steering/go2/e6_control.py:72 rollout | 6.4秒MuJoCo连续运动、实际滤波活动、误差/姿态/成本记录 |
| research/dna_steering/go2/e6_control.py:117 evaluation_worker | 保存每个完整回合轨迹 |
| research/dna_steering/go2/e6_control.py:126 evaluate | 新世界健康/受损配对评价，禁止覆盖目录 |
| research/dna_steering/go2/e6_train.py:17 collect_anchors | 行为策略自身状态采样，环境日程仅选择离线查询时刻 |
| research/dna_steering/go2/e6_train.py:41 branch_cost | 完全恢复物理/控制器状态，对比1.20秒保持与0.10秒后闭环后续代价 |
| research/dna_steering/go2/e6_train.py:63 branch_worker | 同状态33候选、两种时域标签 |
| research/dna_steering/go2/e6_train.py:82 collect | 新划分物理采样与分支预算 |
| research/dna_steering/go2/e6_train.py:120 dataset | 精确读取指定新批次，构造信息条件 |
| research/dna_steering/go2/e6_train.py:136 fit | 复用E5优化目标；同种子四方法共享物理数据，最终检查点固定 |
| research/dna_steering/go2/e6_train.py:172 main | collect/fit/evaluate命令行及单次速度约束监督选项 |
| research/dna_steering/go2/e6_analysis.py:12 trajectory_diagnostics | 配对恢复、命令变化、效能与招募；保留删失 |
| research/dna_steering/go2/e6_analysis.py:54 diagnose_e5 | 固定旧开发轨迹的描述性诊断 |
| research/dna_steering/go2/e6_analysis.py:77 analyze | 配对误差、两层重采样、工况/种子表及结果图 |
| research/dna_steering/go2/e6_analysis.py:135 label_diagnostics | 同状态两种时域最优动作差异及决策代价 |
| research/dna_steering/go2/e6_analysis.py:153 plot_failure | 明确按最差配对恢复航向距离选取描述性案例 |
| research/dna_steering/go2/e6_information.py:15 worker | 相同身体和控制器状态下切换离线隐藏效能假设 |
| research/dna_steering/go2/e6_information.py:33 probe | 有限8世界反事实信息价值；后续控制始终因果 |
| research/dna_steering/go2/e6_validate.py:12 main | 一次E5行为完全复现及精确快照分支重放验证 |
| research/dna_steering/go2/e6_intervention.py:13 worker | 解除前身体轨迹严格一致，解除后零偏移诊断 |
| research/dna_steering/go2/e6_intervention.py:30 run | 32回合离线撤回干预、复用原健康参照及结果对比 |
| research/dna_steering/go2/e6_finalize.py:13 freeze | 确认前冻结20决策头、源码、协议、校准及来源 |
| research/dna_steering/go2/e6_finalize.py:43 facts | 完成预算、信息价值区间、可行候选诊断及拟合模型台账 |

训练权重为NPZ：mean/std/w1/b1/w2/b2，接口与E5相同。标签NPZ按世界保存每锚点43维输入及hold/closed的33×5代价表（J、航向IAE、速度IAE、跌倒、实际秒数）；anchors.csv保存环境评价标签与行为来源。它们不进入策略输入。

初始fit中的同数据评估只用于记录拟合，不是开发或泛化结果。episodes.csv/traces是实际物理评价；summary_faults、summary_nominal、by_seed、by_condition、paired_intervals是派生结果。失败批次保留，不重启旧目录。

