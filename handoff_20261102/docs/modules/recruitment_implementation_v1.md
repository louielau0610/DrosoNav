# 状态依赖招募实现索引

版本 `recruitment-design-v1`，2026-11-01。设计与代码已准备，训练及科研实验未执行；由用户后续交给 Sol High。没有新增科研结果目录。

| 代码位置 | 职责 |
|---|---|
| research/dna_steering/recruitment_models.py:25 `bounds` | 各模型主动参数区间，消融删除固定坐标 |
| research/dna_steering/recruitment_models.py:44 `expand`、:61 `initial` | 参数展开与起始值；支持参数×批量矩阵 |
| research/dna_steering/recruitment_models.py:74 `activation` | 有界非负速率非线性 |
| research/dna_steering/recruitment_models.py:78 `Recruitment`、:84 初始化、:95 `act` | 共用 PID、固定残差、动态调度、双侧招募、人工等价状态实现 |
| research/dna_steering/recruitment_models.py:139 `ADRC`、:145 初始化、:150 `act` | 测量角速度的线性扩展状态观测器参考 |
| research/dna_steering/recruitment_models.py:159 `policy` | 统一策略构造；复用历史 PID/Bio/dual 类但不改变它们 |
| research/dna_steering/recruitment_worlds.py:15 `worlds` | 六条件的合成训练/开发/ID/OOD场景；最终集仅显式确认入口生成 |
| research/dna_steering/recruitment_worlds.py:76 `repeat_worlds` | 按候选顺序复制同一组外生世界，供批量训练 |
| research/dna_steering/recruitment_experiment.py:25 `save` | UTF-8 JSON 写入 |
| research/dna_steering/recruitment_experiment.py:29 `PopulationObjective`、:31 初始化、:35 调用 | 使用原 HeadingPlant 的流式闭环目标，保留每次求值 |
| research/dna_steering/recruitment_experiment.py:62 `Recorder`、:63 初始化、:67 属性转发、:70 `act` | 保存内部招募及共模/门控，兼容原 rollout |
| research/dna_steering/recruitment_experiment.py:78 `evaluate` | 原指标加任务条件、事件后误差、截尾恢复时间 |
| research/dna_steering/recruitment_experiment.py:92 `develop` | 新目录、源码副本、训练、开发选型与冻结；不会调用确认 |
| research/dna_steering/recruitment_experiment.py:158 `confirm` | 从冻结模型实例化独立世界、评价直接干预并保存轨迹 |
| research/dna_steering/recruitment_experiment.py:187 `report` | 种子先聚合，再按世界/条件分层的描述性配对区间 |
| research/dna_steering/recruitment_experiment.py:222 `main` | CLI：develop / confirm / report，无默认启动训练 |
| research/dna_steering/test_recruitment.py:12 `RecruitmentTests` | 五项合成数值/接口检查，不进行优化或科研评价 |

输入沿用 `envs.py` 的5维因果观测。`policy` 接收展开后的全参数，训练器接收主动参数。`fast/slow` 字段在新类中是 residual/base 的兼容字段，不对应实测神经元。`gate` 对招募模型为 q，对调度模型为逻辑门状态。

输出合同、运行命令与未自动实现的分析见 [交接](../../research/dna_steering/recruitment_handoff.md)。运行时源代码副本是独立包；确认推荐从其执行。报告不宣称全局稳定、因果生理复现或论文级统计显著性。

已执行检查：`py -3.12 -m unittest research.dna_steering.test_recruitment -v`，5项通过。数学/控制公式未改变时不重复跑历史检查。原 Phase 1–3、结构归约/生理分析的实现索引保留在 `dna_steering_implementation.md`。
