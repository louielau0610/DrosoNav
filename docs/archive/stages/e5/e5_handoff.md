# E5最终交接：持续跨腿补偿与决策学习

> 历史归档：本文保留本阶段的结果、协议与当时计划；当前任务以[当前主线](../../../current_mainline.md)为准。模型、原始数据与命令工作目录保持原位。

2026-11-04。[正式报告](e5_results.md) | [冻结协议](e5_protocol.md) | [实现](../../../modules/e5_implementation.md)

## 完成状态

三个步骤均已实际完成：E4数据重用的20个决策模型；14784个新协调物理分支；25个新协调决策头及3776次连续闭环评价（含256次事后固定权重动作集合干预）。研究评价零跌倒。所有运行已结束，1243301正式确认已打开冻结，不再选参。

结果：决策目标与持续协调改善候选利用和实际控制；current对冻结ff故障/恢复航向有主要99.5%区间支持的改善。历史与功能效能有局部取舍，路由未建立相对相同新数据/更新数的current/历史组的稳定优势。当前不扩大TER架构；下一步若继续，优先闭环决策训练和恢复退出。

## 数据与模型位置

下列相对`research/dna_steering/results/`：

| 目录 | 内容 |
|---|---|
| go2_e5_decision_reuse_20261104_01 | E4同数据、同网络预算的20个决策目标模型；旧MSE对照与配对区间 |
| go2_e5_coordination_probe_20261104_01 | 1242201，同状态33候选×两持续时间，4224分支、信息价值和候选库最优 |
| go2_e5_coordination_train_20261104_01 | 1242101，32自然世界四时间点，8448分支 |
| go2_e5_coordination_dev_20261104_01 | 1242203，独立自然开发2112分支 |
| go2_e5_coordination_models_20261104_01 | 25决策头、监督协议、分支选择、训练表及利用率 |
| go2_e5_continuous_dev_20261104_01 | 1242202，576个真实闭环开发回合及轨迹 |
| go2_e5_frozen_study_20261104_01 | 确认前冻结25模型、校准、源码、study_protocol.json |
| go2_e5_continuous_confirmation_20261104_01 | 1243301，2880确认回合、配对健康轨迹、主要/次级/工况/种子统计 |
| go2_e5_teacher_reference_20261104_01 | 同确认世界的64个人工需求教师回合，仅单副本 |
| go2_e5_axis_intervention_20261104_01 | 确认后两种子固定权重只允许单通道的256回合，独立标为事后诊断 |
| go2_e5_final_analysis_20261104_01 | 物理总预算、协调区间、候选近似平手、速度不退化的事后可行性诊断及完成状态 |

确认关键文件：episodes.csv、fault_with_nominal.csv、paired_intervals.csv（十主要99.5%）、secondary_information_comparisons.csv（95%描述）、summary_faults.csv、summary_nominal.csv、by_seed.csv、by_condition.csv、recruitment_diagnostics.csv、continuous_results.png、traces/。

## 部署契约

`e5_control.RecruitmentPolicy`：20ms观测，100ms重新选33候选，叠加同161参数名义功能前馈；原S/P裁剪及公共低层不变。自己的tracker和历史记录纠偏后的真实自身命令。current不使用额外历史输入，虽然共享日志/滤波和动作保持含时间结构。

模型加载：`RecruitmentPolicy('current',3501, <冻结研究目录>)`；其余可用short/long/efficacy/routing。ff/pooled/ter为E3冻结迁移对照，heuristic为同干线因果人工协调；teacher为不同名义增益的E3需求参考。决策种子3501–3505映射到干线3301–3305。

权重NPZ为mean/std/w1/b1/w2/b2。不同于旧MSE值预测，本轮网络分数以argmax选候选。short约0.16秒；long约2.56秒，均分段均值压缩；效能组有全段tracker历史。模型/规则信息量不同，不称总参数相等。

## 重要解释边界

同状态候选最优、自然分支选择和真实连续闭环是不同证据。协调联合集合候选更多，完整偏移范数较大；只有范数匹配对照部分排除了命令幅度差异。无额外动作自由度，也没有证明生物来源独特。

current主要改善名义跟踪，额外故障误差未改善；heuristic减少额外故障航向约25%，但速度更差。efficacy有故障速度收益，恢复更差。routing在5种子平均故障/恢复航向均较current差，主要区间跨零，结论是未建立优势，不能宣称普遍劣势或等价。

long成功子集恢复延迟较短，但3.75%未恢复；必须并列删失。健康腿活动变化是配对轨迹差异，不是唯一物理贡献分解。固定人工路由不等于神经网络自主学出同一机制。

本轮没有DAgger、闭环ES、直接闭环梯度或完整TER递归；不把这些未完成机制写入结果。后续可在新开发划分有限采集共享在策略数据，重点优化恢复退出和速度/航向联合代价。

事后限制单通道时current航向反而更好，而开放协调集合时速度更好；这是动作选择中的取舍证据，不能将全部航向进步算作协调或历史收益。对应区间在最终分析axis_intervention_posthoc.csv；未用其重选确认模型。

## 分析与继续

只更新派生统计/图表，不运行物理或训练：

```powershell
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e5_analysis --out research/dna_steering/results/go2_e5_continuous_confirmation_20261104_01
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e5_study
```

不要在已有目录重复branches/fit/control。E5开发1242201/1242202/1242203已打开，确认1243301已打开冻结；E0–E4划分/权重/失败继续保留。新假设使用新目录/开发场景，正式确认另立划分。不要因TER未胜出而删去强简单或人工基线。
