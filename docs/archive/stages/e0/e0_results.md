# E0实际训练与独立确认结果

> 历史归档：本文保留本阶段的结果、协议与当时计划；当前任务以[当前主线](../../../current_mainline.md)为准。模型、原始数据与命令工作目录保持原位。

本报告从已保存结果生成；完整配置、轨迹、优化器和失败均在[本轮目录](../../../../research/dna_steering/results/go2_e0_20261103_01)。原语、观测、坐标核心、Go2和共同低层未改。原配方指共同新任务/身体目标下的原单步监督方式，不是完整历史流水线复刻。

## 实际执行

- 正式方法：7；独立训练种子：[1301, 1302, 1303, 1304, 1305]。
- 共同参考示范40回合，学生采样120回合；训练教师查询51200次。
- 每个种子仅使用40条共同参考与24条本种子学生轨迹；学生数据只在同一种子的各方法之间共享，种子间不交换适应性数据。被排除的共享池尝试另列为开发记录。
- 正式候选物理回合71680，开发回合3150，实际训练物理步277463000（包含共同示范/学生采样）。
- 独立确认9800回合，其中最终预算5600；10个基础世界，镜像/相位/条件属于配对，不是额外独立样本。
- 确认阶段另有1792000次教师查询，仅供活动诊断，未进入策略、训练或模型选择；与训练教师预算分开计数。
- 最终跌倒0次。阶段墙钟与逐拟合物理运行时间见JSON/CSV；并行进程时间之和不等于实际等待时长。
- 正式重启训练流程记录墙钟114.58分钟，另列复用监督前缀耗时；独立确认墙钟14.75分钟。最终预算取128轮以内按开发代价选择的权重，不一定是最后一步。

## 最终预算的全部主要均值

| method | task_cost | early_heading_iae | late_heading_iae | early_speed_iae | late_speed_iae | mechanical_work | mean_P | fall | joint_pass |
|---|---|---|---|---|---|---|---|---|---|
| functional_original | 2.20872 | 0.19236 | 0.29175 | 0.02699 | 0.02426 | 761.69267 | 0.01858 | 0.00000 | 0.00000 |
| functional_repaired | 2.21074 | 0.19216 | 0.29404 | 0.02678 | 0.02357 | 767.49343 | 0.01372 | 0.00000 | 0.00000 |
| generic_repaired | 2.24377 | 0.19231 | 0.29786 | 0.02683 | 0.02716 | 770.76936 | 0.01427 | 0.00000 | 0.02375 |
| functional_ff | 2.21841 | 0.19232 | 0.29408 | 0.02700 | 0.02463 | 764.16368 | 0.01095 | 0.00000 | 0.00000 |
| generic_ff | 2.25005 | 0.19326 | 0.30221 | 0.02650 | 0.02637 | 762.93675 | 0.00496 | 0.00000 | 0.00000 |
| generic_gru | 2.17763 | 0.18258 | 0.30258 | 0.02319 | 0.02810 | 756.52839 | 0.03422 | 0.00000 | 0.13000 |
| functional_compute_matched | 2.19022 | 0.19260 | 0.29695 | 0.02512 | 0.02163 | 763.62642 | 0.00307 | 0.00000 | 0.00375 |

IAE单位分别为rad·s与m；机械功为J。原始未观察时段不伪造为实测误差，任务代价另外包含显式缺失惩罚。P仅为诊断，未进入奖励。

joint_pass是本轮预先设定的方向/速度工程阈值联合通过率，不是关节范围检查；这些阈值未被证明在整个S/P动作域均可达，不能仅凭未通过推断网络结构不足。

| method | heading_mae | speed_mae | response_delay | response_censored | height_min | roll_pitch_max | activity_change | mean_S |
|---|---|---|---|---|---|---|---|---|
| functional_original | 0.21554 | 0.02568 | 0.75275 | 0.03438 | 0.28433 | 0.09341 | 0.00047 | 0.50476 |
| functional_repaired | 0.21883 | 0.02504 | 0.77277 | 0.07187 | 0.28429 | 0.09638 | 0.00067 | 0.49443 |
| generic_repaired | 0.21952 | 0.02880 | 0.81081 | 0.06484 | 0.28444 | 0.09509 | 0.00081 | 0.44358 |
| functional_ff | 0.21685 | 0.02600 | 0.76127 | 0.00000 | 0.28435 | 0.09458 | 0.00066 | 0.47462 |
| generic_ff | 0.22150 | 0.02857 | 0.84641 | 0.10547 | 0.28441 | 0.09665 | 0.00093 | 0.44577 |
| generic_gru | 0.23369 | 0.03014 | 1.08191 | 0.40703 | 0.28457 | 0.08049 | 0.00101 | 0.45335 |
| functional_compute_matched | 0.22303 | 0.02381 | 0.79169 | 0.05547 | 0.28437 | 0.09341 | 0.00066 | 0.48772 |

响应延迟使用实际采样时间，未达到阈值的1.5秒记为截尾并单独报告；积分误差按20ms控制区间右端的实际身体误差积分。

| method | directed_yaw_05 | directed_yaw_15 | change_early_heading_iae | change_late_heading_iae | change_early_speed_iae | change_late_speed_iae |
|---|---|---|---|---|---|---|
| functional_original | 0.01472 | 0.12207 | 0.15713 | 0.26066 | 0.01447 | 0.03389 |
| functional_repaired | 0.01294 | 0.11527 | 0.15782 | 0.26430 | 0.01431 | 0.03291 |
| generic_repaired | 0.00772 | 0.11086 | 0.16013 | 0.26580 | 0.01634 | 0.03480 |
| functional_ff | 0.01119 | 0.11682 | 0.15841 | 0.26284 | 0.01484 | 0.03401 |
| generic_ff | 0.00348 | 0.10942 | 0.16129 | 0.26811 | 0.01582 | 0.03458 |
| generic_gru | 0.00680 | 0.05693 | 0.16813 | 0.28515 | 0.01717 | 0.03316 |
| functional_compute_matched | 0.01057 | 0.10944 | 0.15862 | 0.26654 | 0.01349 | 0.03200 |

实际偏航位移按目标切换方向投影；停止转向事件则按减小事件前角速度的方向投影。动力学变化窗口仅为诊断，不进入训练代价；名义条件无变化事件，该列均值仅来自其余条件。

## 预先规定的主比较

收益为参考减候选的共同任务代价；正值有利于候选。三个主比较采用98.33%种子/基础世界配对区间；其他指标的95%区间为探索性。

| reference | candidate | benefit | low | high | confidence |
|---|---|---|---|---|---|
| functional_original | functional_repaired | -0.00202 | -0.01783 | 0.02063 | 0.98333 |
| functional_compute_matched | functional_repaired | -0.02052 | -0.06747 | 0.02715 | 0.98333 |
| generic_repaired | functional_repaired | 0.03303 | 0.00019 | 0.06444 | 0.98333 |

## 条件分解

| condition | method | task_cost | early_heading_iae | late_heading_iae | speed_mae | mean_P | fall |
|---|---|---|---|---|---|---|---|
| combined | functional_compute_matched | 2.24614 | 0.19288 | 0.29619 | 0.02640 | 0.00295 | 0.00000 |
| combined | functional_ff | 2.27935 | 0.19282 | 0.29346 | 0.02851 | 0.01071 | 0.00000 |
| combined | functional_original | 2.27152 | 0.19278 | 0.29097 | 0.02849 | 0.01820 | 0.00000 |
| combined | functional_repaired | 2.27064 | 0.19259 | 0.29348 | 0.02740 | 0.01339 | 0.00000 |
| combined | generic_ff | 2.30390 | 0.19368 | 0.30206 | 0.03090 | 0.00499 | 0.00000 |
| combined | generic_gru | 2.20661 | 0.18222 | 0.30154 | 0.03157 | 0.03407 | 0.00000 |
| combined | generic_repaired | 2.29884 | 0.19264 | 0.29727 | 0.03099 | 0.01437 | 0.00000 |
| motor | functional_compute_matched | 2.19484 | 0.19419 | 0.29665 | 0.02350 | 0.00293 | 0.00000 |
| motor | functional_ff | 2.22360 | 0.19413 | 0.29498 | 0.02537 | 0.01086 | 0.00000 |
| motor | functional_original | 2.21966 | 0.19405 | 0.29206 | 0.02566 | 0.01823 | 0.00000 |
| motor | functional_repaired | 2.21875 | 0.19380 | 0.29528 | 0.02438 | 0.01348 | 0.00000 |
| motor | generic_ff | 2.26005 | 0.19491 | 0.30419 | 0.02771 | 0.00494 | 0.00000 |
| motor | generic_gru | 2.18731 | 0.18356 | 0.30353 | 0.02992 | 0.03405 | 0.00000 |
| motor | generic_repaired | 2.25288 | 0.19400 | 0.29963 | 0.02800 | 0.01428 | 0.00000 |
| nominal | functional_compute_matched | 2.14419 | 0.19234 | 0.29778 | 0.02171 | 0.00320 | 0.00000 |
| nominal | functional_ff | 2.17055 | 0.19191 | 0.29457 | 0.02418 | 0.01116 | 0.00000 |
| nominal | functional_original | 2.15525 | 0.19201 | 0.29240 | 0.02334 | 0.01893 | 0.00000 |
| nominal | functional_repaired | 2.16241 | 0.19183 | 0.29438 | 0.02331 | 0.01400 | 0.00000 |
| nominal | generic_ff | 2.20588 | 0.19300 | 0.30231 | 0.02692 | 0.00494 | 0.00000 |
| nominal | generic_gru | 2.15680 | 0.18306 | 0.30356 | 0.02918 | 0.03434 | 0.00000 |
| nominal | generic_repaired | 2.19865 | 0.19207 | 0.29815 | 0.02724 | 0.01419 | 0.00000 |
| traction | functional_compute_matched | 2.17573 | 0.19099 | 0.29717 | 0.02362 | 0.00321 | 0.00000 |
| traction | functional_ff | 2.20014 | 0.19044 | 0.29332 | 0.02596 | 0.01110 | 0.00000 |
| traction | functional_original | 2.18844 | 0.19058 | 0.29158 | 0.02521 | 0.01896 | 0.00000 |
| traction | functional_repaired | 2.19116 | 0.19040 | 0.29303 | 0.02505 | 0.01402 | 0.00000 |
| traction | generic_ff | 2.23037 | 0.19143 | 0.30029 | 0.02873 | 0.00497 | 0.00000 |
| traction | generic_gru | 2.15980 | 0.18149 | 0.30169 | 0.02989 | 0.03441 | 0.00000 |
| traction | generic_repaired | 2.22473 | 0.19055 | 0.29639 | 0.02896 | 0.01424 | 0.00000 |

## 每个训练种子

| method | seed | task_cost | early_heading_iae | late_heading_iae | speed_mae | fall |
|---|---|---|---|---|---|---|
| functional_compute_matched | 1301 | 2.19921 | 0.19338 | 0.29398 | 0.02464 | 0.00000 |
| functional_compute_matched | 1302 | 2.19109 | 0.18992 | 0.29984 | 0.02427 | 0.00000 |
| functional_compute_matched | 1303 | 2.17739 | 0.19345 | 0.29580 | 0.02194 | 0.00000 |
| functional_compute_matched | 1304 | 2.19054 | 0.19327 | 0.29855 | 0.02445 | 0.00000 |
| functional_compute_matched | 1305 | 2.19288 | 0.19299 | 0.29657 | 0.02372 | 0.00000 |
| functional_ff | 1301 | 2.21370 | 0.19136 | 0.29404 | 0.02614 | 0.00000 |
| functional_ff | 1302 | 2.22068 | 0.19240 | 0.29361 | 0.02612 | 0.00000 |
| functional_ff | 1303 | 2.21745 | 0.19318 | 0.29504 | 0.02523 | 0.00000 |
| functional_ff | 1304 | 2.21431 | 0.19190 | 0.29403 | 0.02578 | 0.00000 |
| functional_ff | 1305 | 2.22591 | 0.19277 | 0.29369 | 0.02675 | 0.00000 |
| functional_original | 1301 | 2.18945 | 0.19133 | 0.29073 | 0.02519 | 0.00000 |
| functional_original | 1302 | 2.20013 | 0.19083 | 0.29417 | 0.02550 | 0.00000 |
| functional_original | 1303 | 2.21740 | 0.19277 | 0.29119 | 0.02587 | 0.00000 |
| functional_original | 1304 | 2.22941 | 0.19412 | 0.28980 | 0.02646 | 0.00000 |
| functional_original | 1305 | 2.20720 | 0.19273 | 0.29288 | 0.02536 | 0.00000 |
| functional_repaired | 1301 | 2.19854 | 0.19145 | 0.29401 | 0.02486 | 0.00000 |
| functional_repaired | 1302 | 2.20456 | 0.19084 | 0.29551 | 0.02500 | 0.00000 |
| functional_repaired | 1303 | 2.21551 | 0.19298 | 0.29291 | 0.02461 | 0.00000 |
| functional_repaired | 1304 | 2.23392 | 0.19428 | 0.29001 | 0.02681 | 0.00000 |
| functional_repaired | 1305 | 2.20118 | 0.19123 | 0.29777 | 0.02390 | 0.00000 |
| generic_ff | 1301 | 2.22803 | 0.19123 | 0.30126 | 0.02805 | 0.00000 |
| generic_ff | 1302 | 2.24811 | 0.19279 | 0.30474 | 0.02815 | 0.00000 |
| generic_ff | 1303 | 2.26367 | 0.19488 | 0.30062 | 0.02801 | 0.00000 |
| generic_ff | 1304 | 2.26258 | 0.19429 | 0.30230 | 0.02986 | 0.00000 |
| generic_ff | 1305 | 2.24786 | 0.19309 | 0.30215 | 0.02876 | 0.00000 |
| generic_gru | 1301 | 2.23607 | 0.18958 | 0.29624 | 0.03224 | 0.00000 |
| generic_gru | 1302 | 2.12103 | 0.18039 | 0.31197 | 0.02350 | 0.00000 |
| generic_gru | 1303 | 2.16299 | 0.17437 | 0.30313 | 0.03281 | 0.00000 |
| generic_gru | 1304 | 2.22066 | 0.18886 | 0.30036 | 0.03140 | 0.00000 |
| generic_gru | 1305 | 2.14741 | 0.17972 | 0.30121 | 0.03075 | 0.00000 |
| generic_repaired | 1301 | 2.24564 | 0.19257 | 0.29474 | 0.03057 | 0.00000 |
| generic_repaired | 1302 | 2.22464 | 0.19009 | 0.29699 | 0.02810 | 0.00000 |
| generic_repaired | 1303 | 2.25766 | 0.19386 | 0.29763 | 0.02768 | 0.00000 |
| generic_repaired | 1304 | 2.24674 | 0.19196 | 0.29860 | 0.03080 | 0.00000 |
| generic_repaired | 1305 | 2.24418 | 0.19310 | 0.30134 | 0.02683 | 0.00000 |

按共同任务代价确定的最差种子：

| method | seed | task_cost | early_heading_iae | late_heading_iae | speed_mae | fall |
|---|---|---|---|---|---|---|
| functional_compute_matched | 1301 | 2.19921 | 0.19338 | 0.29398 | 0.02464 | 0.00000 |
| functional_ff | 1305 | 2.22591 | 0.19277 | 0.29369 | 0.02675 | 0.00000 |
| functional_original | 1304 | 2.22941 | 0.19412 | 0.28980 | 0.02646 | 0.00000 |
| functional_repaired | 1304 | 2.23392 | 0.19428 | 0.29001 | 0.02681 | 0.00000 |
| generic_ff | 1303 | 2.26367 | 0.19488 | 0.30062 | 0.02801 | 0.00000 |
| generic_gru | 1301 | 2.23607 | 0.18958 | 0.29624 | 0.03224 | 0.00000 |
| generic_repaired | 1303 | 2.25766 | 0.19386 | 0.29763 | 0.02768 | 0.00000 |

## 固定人工参考与历史模型背景

| method | task_cost | early_heading_iae | late_heading_iae | speed_mae | mechanical_work | mean_P | fall |
|---|---|---|---|---|---|---|---|
| historical_functional | 2.28955 | 0.19888 | 0.28790 | 0.02932 | 769.90671 | 0.01917 | 0.00000 |
| reference_original | 2.25519 | 0.19709 | 0.29064 | 0.02739 | 779.56888 | 0.00354 | 0.00000 |
| reference_tuned | 2.15553 | 0.18578 | 0.30299 | 0.02268 | 753.82769 | 0.00039 | 0.00000 |

人工参考仅整定原高层的5个增益，使用相同当前状态和S/P动作域。它未参与神经模型选型或改变共同教师。历史功能模型为801–803，与本轮1301–1305不同，不作为同种子因果对照。

## 健康腿反馈诊断

| method | condition | clamp_cost_increase | task_cost_clamped | task_cost_closed |
|---|---|---|---|---|
| functional_original | combined | 0.01728 | 2.53727 | 2.52000 |
| functional_original | traction | -0.00230 | 2.44274 | 2.44503 |
| functional_repaired | combined | 0.02048 | 2.54189 | 2.52141 |
| functional_repaired | traction | -0.00157 | 2.44734 | 2.44891 |

| method | condition | clamp_change_early_heading_iae_increase | clamp_change_late_heading_iae_increase | clamp_change_early_speed_iae_increase | clamp_change_late_speed_iae_increase | clamp_mechanical_work_increase | clamp_fall_increase |
|---|---|---|---|---|---|---|---|
| functional_original | combined | -0.00007 | -0.00099 | 0.00013 | 0.00482 | 1.48151 | 0.00000 |
| functional_original | traction | -0.00003 | 0.00013 | -0.00003 | 0.00040 | -0.03223 | 0.00000 |
| functional_repaired | combined | -0.00011 | -0.00145 | 0.00024 | 0.00585 | 1.77365 | 0.00000 |
| functional_repaired | traction | -0.00003 | 0.00004 | -0.00007 | 0.00037 | 0.08465 | 0.00000 |

附加640次固定诊断：牵引下降期间令三条健康腿重放对应名义轨迹，受影响腿仍闭环。clamp_cost_increase为重放减正常闭环，正值说明健康腿反馈有益。只比较两种功能递归配方；排除目标依赖实际航向的停止转向族，以保证外部目标相同。该干预采用名义世界活动磁带，是特权诊断，不是部署基线，未用于训练或选模。两配方干预收益差的探索性配对95%区间见healthy_feedback_probe_interval.json；不能据此断言最优跨腿分配或某个S/P通道的因果效能。

上表同时给出真实方向/速度积分误差与机械工作差，检查代价变化是否只来自活动平滑项。身体分项属于探索性诊断，不是新增主比较；不能只凭综合代价差宣称运动分配有效。

## 预算、曲线与失败

逐拟合更新、实际物理步、时间与末段改善见[预算表](../../../../research/dna_steering/results/go2_e0_20261103_01/analysis/training_budget_by_fit.csv)。旧监督计算匹配组的真实额外更新见compute_matched_supervision.json；不能只按文件标签1200解释其实际更新数。

正式唯一执行的种子梯度更新共94000，按5种子批处理实际调用Adam共18800次，学习段状态呈现共90240000。时间匹配组复用原组的1200步前缀，只对之后的额外更新计费，避免把复用计算重复相加；序列预热不计入学习段状态数，但已包含在墙钟。

真实物理搜索权重更新共4480次。每拟合的监督更新、参数量与5种子批处理的监督优化墙钟如下；墙钟包含Python/Torch与同步，不能当作纯GPU内核时间。

| method | actual_supervised_updates | parameter_count | supervised_wall_seconds_five_seed_batch |
|---|---|---|---|
| functional_compute_matched | 12800 | 181 | 186.64336 |
| functional_ff | 1200 | 161 | 181.50141 |
| functional_original | 1200 | 181 | 16.95131 |
| functional_repaired | 1200 | 181 | 185.84016 |
| generic_ff | 1200 | 161 | 176.67100 |
| generic_gru | 1200 | 170 | 185.32911 |
| generic_repaired | 1200 | 181 | 185.83594 |

开发、人工参考整定和被排除尝试另列analysis/development_and_excluded_budget.json。被中断尝试在首次16轮写盘前执行的部分候选回合数无法恢复，明确记为未知，不虚构全项目精确总交互数；正式完成各拟合的回合和物理步完整记录。正式重启墙钟不含复用前400步的监督耗时308.9秒，该时间单列，不能把重启时间冒充全流程耗时。

![学习曲线](../../../../research/dna_steering/results/go2_e0_20261103_01/analysis/learning_curves.png)

![实际转向响应学习曲线](../../../../research/dna_steering/results/go2_e0_20261103_01/analysis/response_learning.png)

响应曲线仅含名义条件中的开始转向、反向和同步切换三族，排除速度单任务与停止转向。该图是冻结结果的探索性解释，未用于选模。综合代价下降与实际偏航进展下降同时发生，解释见[e0_interpretation.md](e0_interpretation.md)。

![按相位的招募](../../../../research/dna_steering/results/go2_e0_20261103_01/analysis/phase_recruitment.png)

![预选案例](../../../../research/dna_steering/results/go2_e0_20261103_01/analysis/fixed_case.png)

![实际路径](../../../../research/dna_steering/results/go2_e0_20261103_01/analysis/fixed_case_path.png)

失败/阈值未通过均保留在analysis/failures_and_threshold_misses.csv，完整条件、逐种子和任务族表见analysis。相位图为描述性，不能把时间采样点当独立样本或据活动相关关系断言因果补偿。

正式确认后未再修改权重、配方或选择规则。科学判断与A/B决策另见e0_interpretation.md及e0_handoff.md。
