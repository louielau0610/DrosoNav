# FlyNav v0.3 DAgger正式结果（2026-10-30）

已完成核心代码、针对性检查、完整冒烟、4轮×3种子实际训练、60个新世界的独立闭环与5类同源OOD，非设计稿。四DAgger模型共享学生状态标签并集；BC-extra严格匹配每轮新增标签和优化步数。各新增174803条标签，五模型各每种子2048次更新；最终2100条episode，独立基础测试世界60个。

**DAgger改善到达，但可靠避障和真实LC4额外贡献仍未成立。**

| 策略 | 到达 | 碰撞 | 超时 |
|---|---:|---:|---:|
| Bio热启动BC（同新场景） | 3.9% | 63.3% | 32.8% |
| Bio BC-extra | 6.1% | 53.3% | 40.6% |
| Bio DAgger | 28.9% | 50.0% | 21.1% |
| Scrambled DAgger | 15.6% | 43.3% | 41.1% |
| Small DAgger | 35.0% | 39.4% | 25.6% |
| MOMENT DAgger | 27.2% | 46.1% | 26.7% |
| 几何Oracle（更多信息） | 78.3% | 0.0% | 21.7% |

Bio相对热启动BC到达+25.0个百分点（95%场景配对区间16.7–33.9），碰撞−13.3（−23.3至−3.3）。BC-extra的到达提升仅2.2个百分点（0.0–5.0），碰撞下降主要伴随更多超时。

**DAgger相对同预算BC-extra净到达+22.8个百分点（15.0–31.7），碰撞−3.3（−11.1至+3.9）。** 不能确认碰撞下降/不恶化；Bio有半数碰撞，仍非可靠避障。Small相对Bio到达+6.1（0.6–12.2），碰撞−10.6（−17.8至−3.9），本批联合表现最佳；MOMENT未明显逊于Bio。真实LC4独立优势及额外数据效率均未获支持。区间为1000次场景bootstrap，3种子先在场景内平均，描述性、未做多重校正。

轨迹证据：41/403031静态近障转向后7.3秒到达、路径4.73m、最小间隙.065m；403030于2.7秒碰撞，接触前末拍gap约.003m仍有前速；403037在约4秒停车，16秒末距目标2.35m。首条成功403029中动态障碍让开，不能单凭它主张主动绕障。所有学生测试及这些例均无专家接管。

下一步优先固定恢复状态分层采样的同预算对照，保持网络/视觉/物理接口不变，使用新的封存测试集；先检验覆盖，再决定跨块记忆。依据为Bio恢复片一致性39.8%、实际恢复11/98、当前新增恢复状态仅贡献1.5–4.4%抽样质量。教师克隆探针103/183到达，覆盖12训练基础组，也不能假定所有状态可救。不进入ROS2/Gazebo/硬件，不启动新的多巴胺或静态主线。

Bio单进程CPU仿真端到端命令时延p50/p95=12.99/13.85ms（含渲染、编码、单个动作网络；2场景/116 ready帧），不与历史双网络时延直接作速度结论。

- [完整中文报告](malecns_fusion_nav/malecns_fusion_nav/results/flynav_v03_dagger_20261029_01/report.md)
- [六问研究判断](malecns_fusion_nav/malecns_fusion_nav/results/flynav_v03_dagger_20261029_01/interpretation.md)
- [执行记录/复现命令](malecns_fusion_nav/malecns_fusion_nav/results/flynav_v03_dagger_20261029_01/execution.md)
- [配对区间](malecns_fusion_nav/malecns_fusion_nav/results/flynav_v03_dagger_20261029_01/paired_comparisons.csv)、[完整指标](malecns_fusion_nav/malecns_fusion_nav/results/flynav_v03_dagger_20261029_01/episode_metrics.csv)
- [三种子学习曲线](malecns_fusion_nav/malecns_fusion_nav/results/flynav_v03_dagger_20261029_01/figures/learning_curves_by_seed.png)、[真实轨迹](malecns_fusion_nav/malecns_fusion_nav/results/flynav_v03_dagger_20261029_01/figures/trajectory_examples.png)、[静态成功例](malecns_fusion_nav/malecns_fusion_nav/results/flynav_v03_dagger_20261029_01/figures/static_turn_success.png)
- [冻结协议](malecns_fusion_nav/malecns_fusion_nav/research/flynav_v03/dagger_protocol.md)、[核心代码](malecns_fusion_nav/malecns_fusion_nav/research/flynav_v03/README.md)

历史实验、失败批和全部轮次权重均保留。正式训练启动于10月29日，最终测试/报告于10月30日完成。
