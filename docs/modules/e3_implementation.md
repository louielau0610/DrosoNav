# E3实现索引

当前阶段入口：[恢复与控制适配正式结果](../../research/dna_steering/e3_control_results.md)、[最终交接](../../research/dna_steering/e3_control_handoff.md)、[完成阶段协议](../../research/dna_steering/e3_control_protocol.md)。下方早期协议/先导保留历史上下文。

[协议](../../research/dna_steering/e3_protocol.md) | [原理](e3_principles.md) | [先导](../../research/dna_steering/e3_handoff.md)

| research/dna_steering/go2/e3_adaptation.py:29 | RecoveryConfig: Initial engineering choices, not fitted values or established optima. |
| research/dna_steering/go2/e3_adaptation.py:38 | MatchedRecoveryConfig: Excitation-time-matched recovery configuration with unexcited uncertainty relaxation. |
| research/dna_steering/go2/e3_adaptation.py:48 | EvidenceRecoveryTracker: Retain E2 downward updates; allow upward updates only with clean excitation. |
| research/dna_steering/go2/e3_adaptation.py:98 | SpeedNeutralDemandTeacher: Task-demand-aligned cross-leg efficacy teacher with speed-neutral yaw recruitment. |
| research/dna_steering/go2/e3_adaptation.py:195 | compute_ter_demand_features_torch: Compute 4 task-demand-aligned TER efficacy-recruitment features in Torch. |
| research/dna_steering/go2/e3_adaptation.py:244 | forward_ter_demand_numpy: NumPy forward pass for task-demand-aligned 221-parameter TERPolicy. |
| research/dna_steering/go2/e3_adaptation.py:318 | bind_demand_ter_torch: Bind demand-aligned TER feature calculation to a Torch TERPolicy instance. |
| research/dna_steering/go2/e3_adaptation.py:370 | RecordingPolicy: Observation-only adapter; records actual policy estimator state before execution. |
| research/dna_steering/go2/e3_adaptation.py:449 | make_actor: Load E2 frozen or E3 adapted weights; count learned and engineered components separately. |
| research/dna_steering/go2/e3_adaptation.py:516 | recovery_config:  |
| research/dna_steering/go2/e3_adaptation.py:520 | matched_recovery_config:  |
| research/dna_steering/go2/e3_adaptation.py:524 | _e3_collect_worker:  |
| research/dna_steering/go2/e3_adaptation.py:556 | _e3_eval_objective_worker:  |
| research/dna_steering/go2/e3_adaptation.py:580 | sequence_loss_e3: Unrolled sequence adaptation loss with low-pass command matching and direct S/P channel supervision. |
| research/dna_steering/go2/e3_adaptation.py:634 | adapt_e3_models: Adapt neural controllers on E3 training worlds (1042101) under identical data and budget. |
| research/dna_steering/go2/e3_calibrate.py:17 | calibration_rows: Replay only own historical commands to reconstruct causal predictor state. |
| research/dna_steering/go2/e3_calibrate.py:30 | collect_nominal:  |
| research/dna_steering/go2/e3_calibrate.py:43 | calibrate: One fixed ridge fit: 8 train bases, 8 held-out bases, four source policies. |
| research/dna_steering/go2/e3_calibrate.py:89 | main:  |
| research/dna_steering/go2/e3_identifier.py:16 | phase_features: 20 shared features; excludes measured foot position and slip being explained. |
| research/dna_steering/go2/e3_identifier.py:32 | center_residual: Same middle-two-leg common-mode subtraction as E2, supports batched rows. |
| research/dna_steering/go2/e3_identifier.py:38 | nominal_prediction:  |
| research/dna_steering/go2/e3_identifier.py:42 | CalibratedEfficacyTracker: Subtract a frozen, healthy-data residual model before either E2 or gated updates. |
| research/dna_steering/go2/e3_identifier.py:73 | ExcitationMatchedCalibratedTracker: Calibrated efficacy tracker matching recovery rate to effective excited observation time. |
| research/dna_steering/go2/e3_metrics.py:5 | sustained_delay: Return start of first sustained run; missing event is NaN and explicitly censored. |
| research/dna_steering/go2/e3_metrics.py:16 | transient_metrics:  |
| research/dna_steering/go2/e3_metrics.py:67 | paired_aftereffects: Same-world nominal rollout is evaluator-only, never available to the controller. |
| research/dna_steering/go2/e3_metrics.py:86 | recovery_evidence_budget: Minimum clean updates ignoring further negative errors: a necessary recovery bound. |
| research/dna_steering/go2/e3_run.py:25 | _fault_role_label:  |
| research/dna_steering/go2/e3_run.py:36 | evaluate_group:  |
| research/dna_steering/go2/e3_run.py:73 | analyze:  |
| research/dna_steering/go2/e3_run.py:179 | run_eval:  |
| research/dna_steering/go2/e3_run.py:249 | pilot:  |
| research/dna_steering/go2/e3_run.py:268 | main:  |
| research/dna_steering/go2/e3_study.py:29 | paired_interval: Independent seed/world resampling; conditions remain nested within each world. |
| research/dna_steering/go2/e3_study.py:47 | representation_interaction: Does new-estimator benefit depend on weights trained with that representation? |
| research/dna_steering/go2/e3_study.py:66 | fault_excess: Post hoc decomposition: fault minus same-controller, same-world nominal tracking. |
| research/dna_steering/go2/e3_study.py:77 | diagnostic_rows: All estimator attribution and repair times use labels only in evaluation. |
| research/dna_steering/go2/e3_study.py:107 | common_stream_shift: Replay two estimators on identical observations/commands: no closed-loop state confound. |
| research/dna_steering/go2/e3_study.py:133 | plot_results:  |
| research/dna_steering/go2/e3_study.py:157 | analyze_study:  |
| research/dna_steering/go2/e3_world.py:8 | fault_strength: 0=nominal, 1=full scheduled fault; linear ramps optionally soften transitions. |
| research/dna_steering/go2/e3_world.py:19 | TransientFaultPlant: Faults belong to the environment, not policy inputs; single leg per case. |
| research/dna_steering/go2/e3_world.py:63 | e3_worlds: Matched nominal/fault cases. Task, onset, leg and severity are independently sampled. |
| research/dna_steering/go2/e3_world.py:103 | e3_rollout: Reuse E2 integration; its legacy fault path sees nominal, with no label passed to actor. |

## 数据契约

case延用E2的events/settings/phase0，新增faults环境时间表及window评价窗口。策略只接收obs=(g,local)，保留自身动作历史，不接收故障标签或切换时刻。

e3_rollout向E2传递名义legacy fault，真实注入由独立plant子类负责。原热身、事件、低层及积分不改。joint_hold沿用E2站立位保持力矩混合定义。

time是命令/估计时刻，sample_time=time+0.02是身体结果时刻；辨识与控制积分分别使用这两个时钟。新增executed_activity和actual_filtered记录受损执行与实际滤波；原filtered_before/after仍是意图滤波。

相位校准新增nominal_bias与corrected_residual轨迹；未校准方法对应列为NaN。校正只进入tracker的观测副本，网络依然接收原始观测。`calibration.json`含20系数、20特征尺度、特征名及拟合协议；开发runner复制该文件后使用副本，避免依赖后来修改的训练文件。

`--world-seed`与`--balanced`选择新开发划分；16世界完整交叉四腿/方向/任务，旧模式可复现首轮。多种子开发中人工教师仅使用第一个种子作为存储标记，各跑一次；不会复制成多个独立模型。

前馈、池化、普通GRU及no_eta也记录旁路tracker，但前述策略不使用其eta控制，不能以日志中的识别率声称策略实现了显式辨识。

episodes.csv保留所有情景与删失/资格/时长。配对名义轨迹只在评价中加载。analyze覆盖本轮派生指标和汇总，不修改权重/物理轨迹。

analyze同时输出逐种子汇总、校准方法相对冻结TER的配对差；对phase_gated方法读取恢复窗口日志，生成recovery_evidence_budget.csv。最低更新次数是假定没有新的负向误差时的必要条件，不是精确恢复时间预测。

当前已有名义残差校准、有限神经适配、开发/确认和研究统计入口；本阶段协议见[E3恢复与控制适配协议](../../research/dna_steering/e3_control_protocol.md)。
