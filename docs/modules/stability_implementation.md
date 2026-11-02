# 稳定性研究：实现索引

2026-11-02，实际完成。新增模块，历史primitive/coordination/replication实现不改。六足65拟合各960、四足20拟合各360；两套主确认192独立基础情境/864配对场景/129600累计预算回合，另640需求闭环/1440急性回合。实际状态见逐方法status.json、frozen.json、confirmation/counts.json及completion.json。路径前缀均为research/dna_steering/。

| 定义 | 职责 |
|---|---|
| stability_core.py:15 Morphology、:21 legs | 腿的几何、相位、数量；HEXAPOD/QUADRUPED是明确的合成形态 |
| stability_core.py:30 MorphologyPlant、:32 __init__、:41 geometry、:46 step | 逐腿状态和节律、可用接触、同一耗散力学及mg/(L/2)载荷系数 |
| stability_core.py:59 InterfacePolicy、:61 __init__、:76 reset、:80 forward | 可变腿数S/P共享招募、完整状态人工FF/递归与C/A；继承既有种子独立net/detach/clip_gradients/single_weights |
| stability_core.py:114 pool、:149 nested_large | 新场景、独立均衡覆盖分组、混合开发配对、严格包含90场景的360训练池 |
| stability_core.py:163 test_worlds | 冻结后新基础世界的速度/执行器/故障配对及独立未见任务 |
| stability_core.py:200 rollout | 保持归一化目标；替换形态对象，支持50/150/300梯度截断并保存力轨迹 |
| stability_run.py:32 save、:36 snapshot、:46 initialize | JSON记录、源码副本、协议与未开测试的数据池 |
| stability_run.py:66 train_one、:127 train | 5种子独立批量Adam、60更新开发、按预算保存最优模型、CPU进程调度与断点续训 |
| stability_run.py:132 load_model、:142 freeze、:151 confirm、:179 main | 逐种子权重拼装；预算完成后冻结；独立测试与CLI |
| stability_analysis.py:18 development | 720预算共同高需求开发小批梯度比较；读取预算720开发误差的四足触发条件 |
| stability_analysis.py:52 mechanism | 共同物理前缀需求查询、配对闭环、固定开发均值活动/去历史/去局部急性干预 |
| stability_analysis.py:127 interval、:135 paired、:139 table | 双轴配对bootstrap、种子×基础情境矩阵与无附加依赖Markdown表 |
| stability_analysis.py:146 motor_readout | 只读目标/实际行程、相位条件S/P活动、伺服误差、力和速度偏差/波动 |
| stability_analysis.py:184 report、:262 figures、:316 main | 逐种子/预算/需求与失败表、四个主比较区间、学习曲线及控制响应图和CLI |
| stability_feasibility.py:13 feasibility | 新四足8个未来已知动作轨迹样本，固定120更新，仅作有限可达性示范 |
| stability_fault_readout.py:9 readout | 已存指标内的同世界故障额外损失与方法间差分，0新仿真；四足为开测后描述 |
| test_stability.py:9 StabilityTests、:10、:24 | 六足输出/动力学/梯度保持与四足逐种子独立，两项必要检查 |

库文件core负责模型/对象，run是执行CLI，analysis负责训练侧诊断与只读报告，feasibility是特权离线轨迹检查；生成的results是研究产物，不是生产控制接口。

输入/输出为(N,7)/(N,L,5)→(N,L)，活动(N,L,2)，单位米。世界的available/noise/target/speed带时间轴；motor_tau/friction/stiffness为(N,L)。每次回合reset，回合内保留活动历史。单模型权重保留长度1种子轴；权重文件不保存形态，需要构造InterfacePolicy(kind,[seed],legs=4或6)后加载。

全局观测顺序：sin航向误差、cos航向误差、vx/.2、vy/.2、偏航角速度、参考速度/.2、速度误差/.2。逐腿顺序：q/.06、纵向滑动速度/.4、实际接触、sin相位、cos相位。六足腿顺序左前/左中/左后/右前/右中/右后；四足左前/左后/右前/右后。前半腿side=+1、后半=-1。输出纵向足目标的公共范围来自B=.03及扩展.04；没有三维足位或关节输出。

结果目录：models/<experiment>/<seed>保存initial、selected、last_<budget>、budget_<budget>以及对应开发逐回合表；budget文件来自预算以内最低开发目标，不是预算末次。方法级resume.pt是最近60更新的完整Adam/曲线断点。source保留启动时源码，frozen_source保留开测前源码；execution_amendments.json记录嵌套数据池及进程续训，原始大池生成物另保留。

验证命令：`py -3.12 -m unittest research.dna_steering.test_stability -v`。执行命令见[协议](../../research/dna_steering/stability_protocol.md)及最终交接。原理见[stability_principles.md](stability_principles.md)。不重复执行历史测试，不将这些一致性检查当性能证据。
