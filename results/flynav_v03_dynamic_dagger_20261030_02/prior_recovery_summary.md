# FlyNav v0.3 Recovery-Aware Replay A 正式结果

2026-10-30。**NO-GO：当前15%等类型/重复受限采样器未达到预定收益，暂不采用。** R0–R5实际完成；B的揭盲前稀缺条件未触发，R6不进入B。

18次同期训练、每模型/种子2048更新（总36864）、120个全新主测试世界×3种子、180个不同世界的同起点恢复库（每类60）和五类同源OOD，共6840条实际episode。训练池、BC热启动、参数集合、视觉、动作、控制延迟、教师及物理相同，唯一干预为采样器；新训练标签0。旧28.9%不是本次同期基线。

| 策略 | 到达 | 碰撞 | 超时 |
|---|---:|---:|---:|
| Bio Standard | 36.7% | 38.1% | 25.3% |
| Bio Recovery | 33.1% | 43.9% | 23.1% |
| Small Standard | 43.3% | 37.8% | 18.9% |
| Small Recovery | 30.0% | 48.1% | 21.9% |
| Scrambled Standard | 40.0% | 36.1% | 23.9% |
| Scrambled Recovery | 24.2% | 41.1% | 34.7% |
| 几何教师（更多信息） | 75.0% | 0.0% | 25.0% |

主比较Bio Recovery−Standard：到达−3.6个百分点，95%世界配对区间[−8.6,+1.7]；碰撞+5.8[+0.3,+11.7]。到达上界仅+1.7，足以排除预定+10量级的收益；碰撞区间上界超过+5安全门槛。不能由此断言任意小效应或所有恢复覆盖方法都无效。

同起点库：Bio Standard到达45.6%/碰撞33.7%，Recovery39.1%/37.2%；到达差−6.5[−9.3,−4.1]，碰撞+3.5[+0.9,+6.1]。独立教师98/180到达、40碰撞、42超时。教师能恢复的98世界中学生到达81.0%→69.7%，差−11.2[−15.6,−6.8]；教师未恢复的82世界全部保留，没有挑成功起点。

Small主到达差−13.3个百分点[−17.8,−8.6]、碰撞+10.3[+4.2,+16.1]；Scrambled到达−15.8[−20.0,−11.9]、碰撞+5.0[+0.3,+10.0]。Bio受损较小的到达交互是探索性相对抗退化信号，不是正采样收益。Bio Recovery与Small Recovery的联合差异未清晰，Scrambled一个种子回退0轮；真实LC4独特任务价值仍未确立。Small Standard的主任务到达点估计最高。

重要解释：新三类定义较宽，Standard实际已有18.9–20.9%恢复抽样；Recovery14.999%把近障约3%提高到5%、转向后约.6–.9%提高到约5%，同时把停滞15–17%降到5%。本批是这套类型重配/多样性限制的检验，不能称提高总恢复数量。恢复帧每完整池曝光epoch≤4、全程≤8，全部原始身份与重复计数保留。

实际几何绕行成功：Bio Recovery 41/503050，8.4秒到达、路径5.14m、最小间隙.122m；直达目标线会与膨胀静态障碍相交，实际偏离直线.444m。503032在2.0秒保持动作0碰撞；503029在16秒超时，仍距目标3.29m。轨迹均无专家接管。

下一步保留Standard，优先做训练侧标签语义/可干预时机/教师可行性诊断；新配比、标签或择模须新协议/新测试。本轮不新增B采集，不扩网络/GRU，不进入ROS2/Gazebo、实机、多巴胺或静态主线。

- [完整正式报告](malecns_fusion_nav/malecns_fusion_nav/results/flynav_v03_recovery_A_20261030_02/report.md)、[研究判断](malecns_fusion_nav/malecns_fusion_nav/results/flynav_v03_recovery_A_20261030_02/interpretation.md)、[执行与复现](malecns_fusion_nav/malecns_fusion_nav/results/flynav_v03_recovery_A_20261030_02/execution.md)
- [主配对区间](malecns_fusion_nav/malecns_fusion_nav/results/flynav_v03_recovery_A_20261030_02/paired_comparisons.csv)、[同起点区间](malecns_fusion_nav/malecns_fusion_nav/results/flynav_v03_recovery_A_20261030_02/snapshot_paired_comparisons.csv)、[原始指标](malecns_fusion_nav/malecns_fusion_nav/results/flynav_v03_recovery_A_20261030_02/episode_metrics.csv)
- [冻结协议](malecns_fusion_nav/malecns_fusion_nav/research/flynav_v03/recovery_protocol.md)、[代码入口](malecns_fusion_nav/malecns_fusion_nav/research/flynav_v03/README.md)
- [真实轨迹图](malecns_fusion_nav/malecns_fusion_nav/results/flynav_v03_recovery_A_20261030_02/figures/trajectory_examples.png)、[逐种子曲线](malecns_fusion_nav/malecns_fusion_nav/results/flynav_v03_recovery_A_20261030_02/figures/training_by_seed.png)、[抽样类型分布](malecns_fusion_nav/malecns_fusion_nav/results/flynav_v03_recovery_A_20261030_02/figures/sampling_types.png)

按世界先平均3种子，再1000次世界bootstrap；120主世界与180恢复世界分别统计，OOD不增加独立样本数。结构及类别比较为探索性、未做多重校正，区间条件于当前3种子。全部原始数据、失败与权重保留。
