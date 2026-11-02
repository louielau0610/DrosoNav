# FlyNav v0.3 Recovery-Aware Replay A：正式报告

**结论：NO-GO for adopting this sampler as an established improvement.**

主比较Bio Recovery−Bio Standard：到达差-3.6 [-8.6, +1.7]个百分点；碰撞差+5.8 [+0.3, +11.7]个百分点。成功差区间上界低于+10个百分点，本批可排除这一量级的收益（描述性区间）。碰撞差区间仍容许超过+5个百分点的恶化，未满足安全区间门槛。

## 1. 实际执行与唯一变量

本批已完成同期重训、120新世界无接管闭环、独立冻结恢复快照及五类OOD。Standard和Recovery均使用相同最终四轮DA池与原专家集、相同BC热启动及2048更新；不是沿用历史28.9%作对照。历史成绩来自逐轮在线DAgger/旧测试，不能与本批冻结池重训混用样本或作配对效应。

Bio、Small、Scrambled均做两臂×3种子，共18次完整训练/36864更新。batch64、每512更新重置AdamW、lr.001、wd.001；层、参数集合、视觉、输入、归一化、动作空间、延迟、物理任务、教师/奖励均未改。可训策略参数Bio/Scrambled=5139、Small=4998，包含未用模块的注册数量沿用原架构。选型使用24新验证世界及同一碰撞约束规则，含0轮候选；120主测试及快照评价在全部训练/选型完成后才开放。

来源/阈值/字段详见[冻结协议](recovery_protocol.md)、[字段映射](field_mapping.md)、[执行记录](execution.md)。所有旧结果只读。本批训练新标签/新监督查询=0；原11905帧的物理历史按已存动作重建，所有context和终点核对一致，未存warmup命令的120次诊断调用单列。3个新DA池57054/58311/59438有效帧，合计174803，而非每种子174803。

## 2. 标签、真实支持与重复

| 种子 | 类型 | 原始帧标识 | episode | 连续段 | 世界 |
|---|---|---|---|---|---|
| 41 | normal | 42701 | 760 | 1302 | 120 |
| 41 | near_obstacle_recovery | 4637 | 530 | 649 | 115 |
| 41 | stalled | 20793 | 228 | 262 | 78 |
| 41 | post_turn_misaligned | 828 | 72 | 81 | 37 |
| 42 | normal | 41512 | 760 | 1276 | 120 |
| 42 | near_obstacle_recovery | 4741 | 529 | 652 | 113 |
| 42 | stalled | 22621 | 267 | 310 | 91 |
| 42 | post_turn_misaligned | 1342 | 82 | 106 | 39 |
| 43 | normal | 41646 | 760 | 1299 | 120 |
| 43 | near_obstacle_recovery | 4290 | 532 | 666 | 113 |
| 43 | stalled | 24436 | 278 | 354 | 96 |
| 43 | post_turn_misaligned | 971 | 62 | 76 | 38 |

标签优先级near→stalled→post-turn→normal。阈值和1秒完整过去均按协议冻结，元数据只用于抽样/评价；不输入学生。不同帧标识不等于独立物理状态，重复前缀/相邻帧及同世界episode仍相关；统计以世界为单位。

| 种子 | 方法 | 实际恢复占比 | 不同恢复帧ID | 总不同帧ID | 恢复帧每完整池epoch最大重复 | 恢复帧全程最大重复 | 所有帧全程最大重复 |
|---|---|---|---|---|---|---|---|
| 41 | Standard | 18.9% | 15884 | 42480 | 6 | 7 | 165 |
| 41 | Recovery | 15.0% | 8979 | 40139 | 4 | 8 | 153 |
| 42 | Standard | 20.5% | 17294 | 42778 | 6 | 8 | 168 |
| 42 | Recovery | 15.0% | 9428 | 40266 | 4 | 8 | 141 |
| 43 | Standard | 20.9% | 17664 | 42924 | 5 | 7 | 164 |
| 43 | Recovery | 15.0% | 9012 | 39927 | 4 | 8 | 144 |

Standard忠实保留原源/启动配方；按本轮较宽标签，其恢复比例已经18.9–20.9%。Recovery的15%并非提高总恢复比例，而是三类等额目标、类型内episode均匀、帧/episode重复限制的组合采样干预；不能把结果解释为单纯“增加恢复总量”的因果检验。常规启动帧为保留原配方使用16更新多样性窗口，不受恢复完整池epoch上限冒名覆盖；其较高全程重复在表中照实呈现。

每恢复帧每完整池曝光epoch≤4，epoch长度由有效池帧数/64向上取整；本批每帧全程≤8，batch同episode≤4。三类型容量不足时按预设顺序调配其他恢复类，最后才normal补位，实际类型和shortfall见plans/batch_statistics_*、sampling_type_distribution.csv。全部原始抽样顺序在plans/<seed>_<method>.npz，以state_id连接data/state_index_<seed>.csv，逐帧/段/episode重复均可复核。

开发批_01在揭盲前发现短窗口允许少数恢复帧全程重复112次，停止保留；正式_02补充完整池epoch上限，从原相同BC重新训练，不使用开发权重。该修正只依据训练抽样重复统计。

![标签/实际抽样分布](figures/sampling_types.png)

## 3. 120新世界主结果

| 策略 | 到达 | 碰撞 | 超时 | 停车秒 | 方向恢复 |
|---|---|---|---|---|---|
| Bio Standard | 36.7% | 38.1% | 25.3% | 3.344 | 22.5% |
| Bio Recovery | 33.1% | 43.9% | 23.1% | 2.962 | 25.6% |
| Small Standard | 43.3% | 37.8% | 18.9% | 2.475 | 22.2% |
| Small Recovery | 30.0% | 48.1% | 21.9% | 2.919 | 18.1% |
| Scrambled Standard | 40.0% | 36.1% | 23.9% | 3.183 | 24.4% |
| Scrambled Recovery | 24.2% | 41.1% | 34.7% | 4.471 | 22.5% |
| Oracle | 75.0% | 0.0% | 25.0% | 3.417 | 65.8% |

各学生360条clean episode=120世界×3种子，Oracle120条且使用更多几何。到达/碰撞/超时互斥，停车/方向恢复不代替任务终点。辅助连续量按episode等权平均，不把撞死前短路程当高效率。路径效率列保存(goal距离−到达容差)的直线路径下界/实际后续路径，成功外为0；它不是标准SPL。

| 配对左−右 | 指标 | 差及95%区间（百分点） |
|---|---|---|
| Bio Recovery − Bio Standard | success | -3.6 [-8.6, +1.7] |
| Bio Recovery − Bio Standard | collision | +5.8 [+0.3, +11.7] |
| Bio Recovery − Bio Standard | timeout | -2.2 [-7.5, +3.1] |
| Small Recovery − Small Standard | success | -13.3 [-17.8, -8.6] |
| Small Recovery − Small Standard | collision | +10.3 [+4.2, +16.1] |
| Small Recovery − Small Standard | timeout | +3.1 [-1.7, +8.1] |
| Scrambled Recovery − Scrambled Standard | success | -15.8 [-20.0, -11.9] |
| Scrambled Recovery − Scrambled Standard | collision | +5.0 [+0.3, +10.0] |
| Scrambled Recovery − Scrambled Standard | timeout | +10.8 [+6.1, +15.3] |
| Bio Recovery − Small Recovery | success | +3.1 [-2.5, +8.6] |
| Bio Recovery − Small Recovery | collision | -4.2 [-10.3, +1.9] |
| Bio Recovery − Small Recovery | timeout | +1.1 [-4.2, +5.8] |
| Bio Recovery − Scrambled Recovery | success | +8.9 [+4.7, +13.1] |
| Bio Recovery − Scrambled Recovery | collision | +2.8 [-2.5, +8.1] |
| Bio Recovery − Scrambled Recovery | timeout | -11.7 [-16.4, -7.5] |

主比较为Bio两臂；其他及结构×采样交互为探索性，未做多重校正。先在每世界内平均3种子，再1000次世界bootstrap；不把训练/验证帧、episode、种子或快照扩成独立世界。区间条件于这3个训练种子，未充分估计总体种子方差。采样效应与结构交互见sampler_structure_interactions.csv。

![联合终点](figures/endpoints.png)

## 4. 同起点Recovery Snapshot Bank

实际冻结180个快照，来自180个独立世界，类型{'near_obstacle_recovery': 60, 'stalled': 60, 'post_turn_misaligned': 60}。每世界最多1快照，全部策略从同物理状态、延迟队列、RNG、光流前帧/掩码、局部滤波及16步块内视觉历史继续，时限为原160步减已用步数。噪声、光流历史、队列恢复及与原执行路径一致性已作专门检查。

快照优先来自固定历史Bio/Small访问，未出现目标类才用冻结的合法动作前缀，完整分来源结果在snapshot_source_summary.csv。类型分配固定随机均衡以避开seed%3动态世界规则；纳入不看教师结果。捕获在当前render之前，无未来帧、几何真值或恢复标签输入学生。

| 策略 | 到达 | 碰撞 | 超时 | 停车秒 | 方向恢复 |
|---|---|---|---|---|---|
| Bio Standard | 45.6% | 33.7% | 20.7% | 2.371 | 34.6% |
| Bio Recovery | 39.1% | 37.2% | 23.7% | 2.126 | 33.9% |
| Small Standard | 40.2% | 39.3% | 20.6% | 2.328 | 39.4% |
| Small Recovery | 38.0% | 41.1% | 20.9% | 2.275 | 36.7% |
| Scrambled Standard | 43.7% | 35.7% | 20.6% | 2.237 | 37.8% |
| Scrambled Recovery | 30.6% | 34.1% | 35.4% | 2.772 | 30.0% |
| Oracle | 54.4% | 22.2% | 23.3% | 2.817 | 43.3% |

| 教师条件子集 | 策略 | 世界数 | 到达 | 碰撞 | 超时 | 前2秒进展m | 方向恢复 |
|---|---|---|---|---|---|---|---|
| teacher_restored | Bio Standard | 98 | 81.0% | 13.6% | 5.4% | 0.800 | 56.1% |
| teacher_restored | Bio Recovery | 98 | 69.7% | 16.0% | 14.3% | 0.805 | 52.4% |
| teacher_restored | Small Standard | 98 | 72.1% | 19.7% | 8.2% | 0.818 | 63.6% |
| teacher_restored | Small Recovery | 98 | 68.4% | 22.1% | 9.5% | 0.802 | 57.1% |
| teacher_restored | Scrambled Standard | 98 | 78.6% | 15.0% | 6.5% | 0.798 | 59.9% |
| teacher_restored | Scrambled Recovery | 98 | 55.1% | 14.3% | 30.6% | 0.715 | 46.9% |
| teacher_restored | Oracle | 98 | 100.0% | 0.0% | 0.0% | 0.838 | 72.4% |
| teacher_not_restored | Bio Standard | 82 | 3.3% | 57.7% | 39.0% | 0.198 | 8.9% |
| teacher_not_restored | Bio Recovery | 82 | 2.4% | 62.6% | 35.0% | 0.211 | 11.8% |
| teacher_not_restored | Small Standard | 82 | 2.0% | 62.6% | 35.4% | 0.211 | 10.6% |
| teacher_not_restored | Small Recovery | 82 | 1.6% | 63.8% | 34.6% | 0.227 | 12.2% |
| teacher_not_restored | Scrambled Standard | 82 | 2.0% | 60.6% | 37.4% | 0.207 | 11.4% |
| teacher_not_restored | Scrambled Recovery | 82 | 1.2% | 57.7% | 41.1% | 0.199 | 9.8% |
| teacher_not_restored | Oracle | 82 | 0.0% | 48.8% | 51.2% | 0.166 | 8.5% |

教师成功/未成功是固定规划器在相同剩余时限内的事后描述，不是绝对可解/不可解证明。全库主结果没有筛掉任何教师失败快照。前2秒进展在提前终止时用实际较短时长，仍须联合看碰撞；方向恢复要求经历恢复状态后，连续.5秒normal、目标偏角≤25°且实测前速>.25m/s。首次恢复时刻只在恢复者中可观测，未恢复为删失；再次陷入恢复的条件比例及类型/来源、同起点首动作专家一致性见snapshot_summary.csv。

| 同起点配对 | 指标 | 差及95%区间（百分点） |
|---|---|---|
| Bio Recovery − Bio Standard | success | -6.5 [-9.3, -4.1] |
| Bio Recovery − Bio Standard | collision | +3.5 [+0.9, +6.1] |
| Bio Recovery − Bio Standard | timeout | +3.0 [+0.6, +5.6] |
| Small Recovery − Small Standard | success | -2.2 [-5.0, +0.6] |
| Small Recovery − Small Standard | collision | +1.9 [-1.1, +4.8] |
| Small Recovery − Small Standard | timeout | +0.4 [-2.0, +3.0] |
| Scrambled Recovery − Scrambled Standard | success | -13.1 [-17.0, -9.4] |
| Scrambled Recovery − Scrambled Standard | collision | -1.7 [-4.8, +1.3] |
| Scrambled Recovery − Scrambled Standard | timeout | +14.8 [+11.1, +18.3] |
| Bio Recovery − Small Recovery | success | +1.1 [-1.9, +4.1] |
| Bio Recovery − Small Recovery | collision | -3.9 [-6.9, -0.9] |
| Bio Recovery − Small Recovery | timeout | +2.8 [+0.0, +5.7] |
| Bio Recovery − Scrambled Recovery | success | +8.5 [+5.7, +11.1] |
| Bio Recovery − Scrambled Recovery | collision | +3.1 [+0.6, +5.6] |
| Bio Recovery − Scrambled Recovery | timeout | -11.7 [-14.4, -8.7] |

## 5. 训练曲线、检查点与OOD

曲线是24验证世界各轮真实rollout，非测试曲线。0/512/1024/1536/2048更新全部保存；相同初始化两臂0轮验证确定性复用，最终测试没有轨迹复用。若所选0轮，明确表示本配方未通过验证选择，而非新训练有效。

![三种子训练曲线](figures/training_by_seed.png)

| 策略 | 种子 | 所选更新 |
|---|---|---|
| Bio Standard | 41 | 1536 |
| Bio Recovery | 41 | 2048 |
| Small Standard | 41 | 2048 |
| Small Recovery | 41 | 2048 |
| Scrambled Standard | 41 | 2048 |
| Scrambled Recovery | 41 | 2048 |
| Bio Standard | 42 | 1536 |
| Bio Recovery | 42 | 512 |
| Small Standard | 42 | 2048 |
| Small Recovery | 42 | 2048 |
| Scrambled Standard | 42 | 1536 |
| Scrambled Recovery | 42 | 1024 |
| Bio Standard | 43 | 2048 |
| Bio Recovery | 43 | 1536 |
| Small Standard | 43 | 2048 |
| Small Recovery | 43 | 1536 |
| Scrambled Standard | 43 | 1536 |
| Scrambled Recovery | 43 | 0 |

| 策略 | OOD/同源clean | 到达 | 碰撞 | 超时 |
|---|---|---|---|---|
| Bio Standard | clean | 33.3% | 33.3% | 33.3% |
| Bio Recovery | clean | 30.6% | 30.6% | 38.9% |
| Small Standard | clean | 44.4% | 36.1% | 19.4% |
| Small Recovery | clean | 30.6% | 38.9% | 30.6% |
| Scrambled Standard | clean | 38.9% | 30.6% | 30.6% |
| Scrambled Recovery | clean | 25.0% | 27.8% | 47.2% |
| Oracle | clean | 75.0% | 0.0% | 25.0% |
| Bio Standard | low_texture | 36.1% | 22.2% | 41.7% |
| Bio Recovery | low_texture | 19.4% | 11.1% | 69.4% |
| Small Standard | low_texture | 36.1% | 44.4% | 19.4% |
| Small Recovery | low_texture | 27.8% | 47.2% | 25.0% |
| Scrambled Standard | low_texture | 27.8% | 38.9% | 33.3% |
| Scrambled Recovery | low_texture | 11.1% | 38.9% | 50.0% |
| Oracle | low_texture | 75.0% | 0.0% | 25.0% |
| Bio Standard | occlusion | 16.7% | 83.3% | 0.0% |
| Bio Recovery | occlusion | 16.7% | 83.3% | 0.0% |
| Small Standard | occlusion | 16.7% | 83.3% | 0.0% |
| Small Recovery | occlusion | 16.7% | 83.3% | 0.0% |
| Scrambled Standard | occlusion | 16.7% | 83.3% | 0.0% |
| Scrambled Recovery | occlusion | 13.9% | 83.3% | 2.8% |
| Oracle | occlusion | 75.0% | 0.0% | 25.0% |
| Bio Standard | noise | 38.9% | 44.4% | 16.7% |
| Bio Recovery | noise | 30.6% | 47.2% | 22.2% |
| Small Standard | noise | 27.8% | 63.9% | 8.3% |
| Small Recovery | noise | 25.0% | 66.7% | 8.3% |
| Scrambled Standard | noise | 33.3% | 50.0% | 16.7% |
| Scrambled Recovery | noise | 19.4% | 55.6% | 25.0% |
| Oracle | noise | 75.0% | 0.0% | 25.0% |
| Bio Standard | fast | 33.3% | 33.3% | 33.3% |
| Bio Recovery | fast | 27.8% | 27.8% | 44.4% |
| Small Standard | fast | 44.4% | 38.9% | 16.7% |
| Small Recovery | fast | 27.8% | 41.7% | 30.6% |
| Scrambled Standard | fast | 41.7% | 30.6% | 27.8% |
| Scrambled Recovery | fast | 25.0% | 27.8% | 47.2% |
| Oracle | fast | 66.7% | 0.0% | 33.3% |
| Bio Standard | frame_drop | 36.1% | 33.3% | 30.6% |
| Bio Recovery | frame_drop | 50.0% | 44.4% | 5.6% |
| Small Standard | frame_drop | 44.4% | 55.6% | 0.0% |
| Small Recovery | frame_drop | 27.8% | 69.4% | 2.8% |
| Scrambled Standard | frame_drop | 41.7% | 44.4% | 13.9% |
| Scrambled Recovery | frame_drop | 25.0% | 50.0% | 25.0% |
| Oracle | frame_drop | 75.0% | 0.0% | 25.0% |

OOD每条件仅12同源基础世界；clean行同样只取这12组。变体不增加独立样本数，OOD不参与选型；配对区间另存ood_paired_comparisons.csv。教师训练探针不筛数据，成功与失败全部保留：

| 种子 | 类型 | 探针episode | 世界 | 到达 | 碰撞 | 超时 |
|---|---|---|---|---|---|---|
| 41 | near_obstacle_recovery | 30 | 30 | 21 | 5 | 4 |
| 41 | stalled | 30 | 30 | 8 | 0 | 22 |
| 41 | post_turn_misaligned | 30 | 30 | 29 | 0 | 1 |
| 42 | near_obstacle_recovery | 30 | 30 | 17 | 7 | 6 |
| 42 | stalled | 30 | 30 | 11 | 0 | 19 |
| 42 | post_turn_misaligned | 30 | 30 | 25 | 0 | 5 |
| 43 | near_obstacle_recovery | 30 | 30 | 20 | 8 | 2 |
| 43 | stalled | 30 | 30 | 11 | 0 | 19 |
| 43 | post_turn_misaligned | 30 | 30 | 28 | 0 | 2 |

## 6. 实际轨迹与端到端时延

![绕行成功/碰撞/停滞](figures/trajectory_examples.png)

| 终点 | 策略/种子/世界 | 秒 | 路径m | 末态距目标m | 末拍入队/执行 | 原轨迹 |
|---|---|---|---|---|---|---|
| success | Bio Recovery/41/503050 | 8.4 | 5.14 | 0.34 | 1/3 | [JSON](trajectories/closed_loop_BioTrainable_Recovery_41_clean_503050.json) |
| collision | Bio Recovery/41/503032 | 2.0 | 1.10 | 3.93 | 0/0 | [JSON](trajectories/closed_loop_BioTrainable_Recovery_41_clean_503032.json) |
| timeout | Bio Recovery/41/503029 | 16.0 | 1.74 | 3.29 | 7/7 | [JSON](trajectories/closed_loop_BioTrainable_Recovery_41_clean_503029.json) |

成功例按固定策略/种子/世界顺序寻找：静态障碍、直达目标线会与膨胀障碍相交、实际路径偏离直线>.15m并在近障时转向且无碰撞到达。它是几何绕行行为证据，不是LC4感知机制的因果证据。若未观察到某类轨迹，表中明确缺席，不伪造。所有学生例无教师接管，队列一拍执行差异保留。

| 策略 | ready帧 | 端到端p50/p95 ms |
|---|---|---|
| Bio Standard | 203 | 37.22/42.18 |
| Bio Recovery | 318 | 38.55/49.42 |
| Small Standard | 173 | 35.47/81.18 |
| Small Recovery | 318 | 36.18/41.83 |
| Scrambled Standard | 199 | 39.27/56.27 |
| Scrambled Recovery | 199 | 37.71/41.80 |

时延在训练/并行评价后单进程、CPU线程1，seed41首2个主测试世界回放，从render到原视觉、context、块历史和单个动作网络命令；不含几何标签/教师/物理推进/写盘，不含真实相机与驱动。回放不增加结果样本量。不同访问轨迹导致帧数不同，不能据此把时延差归因于采样算法加速。

## 7. 判断与交付

预定义目标是否达到：False。成功差区间上界低于+10个百分点，本批可排除这一量级的收益（描述性区间）。碰撞差区间仍容许超过+5个百分点的恶化，未满足安全区间门槛。 B预设覆盖触发为False，决定在A揭盲前保存；本批不以测试成绩临时启动B。

恢复分层没有改变学生信息边界；新标签定义与原phase不同，Standard已有更高总恢复占比，故结论限于本批15%等类型/重复受限采样配方。教师自身不可恢复、标签需要不可见状态、时序记忆与优化仍需由数据区分，不能凭负结果就扩网络或输入几何。

详细研究判断在interpretation.md；复现见execution.md。原始逐世界episode_metrics.csv、snapshot_metrics.csv、抽样计划/重复、索引/连续段、每轮PT状态、配置/源码及图均已保存。历史DAgger28.9%只作背景，不冒充本批Standard。当前不进入ROS2/Gazebo、实机、多巴胺、GRU或静态主线。
