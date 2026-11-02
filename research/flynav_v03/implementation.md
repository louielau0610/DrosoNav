# FlyNav v0.3 implementation index

Current definitions; historical experiments and initial snapshots remain unchanged.

## DAgger module responsibilities

- `dagger_collect.py`: causal input whitelist, student/expert action separation, one-step queue logs, exact label quota, state-clone recovery probes. Geometry is stored only for labels/evaluation.
- `dagger_train.py`: original training-only bank, fixed old/new and startup sampling, selected-frame loss, existing policy updates, validation collision constraint.
- `dagger_run.py`: frozen initialization, four rounds of shared student data and matched expert-only BC, checkpoints, validation-only selection, per-seed artifacts.
- `dagger_evaluate.py`: opens fresh test only after all training completes, no online teacher for students, post-rollout expert annotation, deterministic round-zero aliases, separate sequential timing.
- `dagger_report.py`: scene-paired bootstrap, joint endpoint tables, real learning/trajectory figures and Chinese report; never updates policies.
- `dagger_tests.py`: only new causal/queue, quota and split/prefix checks. No static or historical experiment reruns.

## __init__.py

## __init__.py

## __init__.py


## Recovery A module responsibilities

- `recovery_data.py`: CLI init/index; actual geometry/history labels, original-state reconstruction, identity/segment coverage and diagnostic probes. No new supervision.
- `recovery_train.py`: CLI plans/train; fixed final-pool Standard/Recovery replay, complete-pool recovery caps, per-step logs and validation-only selection.
- `recovery_world.py`: library for complete pre-render state/history capture, restore, unchanged-policy execution and post-rollout annotations.
- `recovery_evaluate.py`: CLI bank/evaluate/timing; frozen independent starts, unblinding gate, shared-world execution and reference recovery.
- `recovery_report.py`: CLI statistics/figures/report; primary endpoints, teacher-conditional snapshots, type/episode/segment draws and descriptive interactions.
- `recovery_tests.py`: focused sampler/causality/snapshot/parity checks, separate from historical tests.

## __init__.py


## balance.py

- `research/flynav_v03/balance.py:16` — `head_inputs`.
- `research/flynav_v03/balance.py:22` — `train`.

## balance_report.py

- `research/flynav_v03/balance_report.py:15` — `deployment_cost`.
- `research/flynav_v03/balance_report.py:35` — `generate`.

## dagger_collect.py

- `research/flynav_v03/dagger_collect.py:13` — `pack`.
- `research/flynav_v03/dagger_collect.py:30` — `combine`.
- `research/flynav_v03/dagger_collect.py:34` — `policy_action`.
- `research/flynav_v03/dagger_collect.py:39` — `world_snapshot`.
- `research/flynav_v03/dagger_collect.py:45` — `restore_world`.
- `research/flynav_v03/dagger_collect.py:52` — `expert_recovery`.
- `research/flynav_v03/dagger_collect.py:63` — `collect_episode`.

## dagger_evaluate.py

- `research/flynav_v03/dagger_evaluate.py:17` — `load_policy`.
- `research/flynav_v03/dagger_evaluate.py:24` — `GeometryReferenceProposal`.
- `research/flynav_v03/dagger_evaluate.py:26` — `GeometryReferenceProposal.__call__`.
- `research/flynav_v03/dagger_evaluate.py:31` — `offline_agreement`.
- `research/flynav_v03/dagger_evaluate.py:48` — `evaluate_job`.
- `research/flynav_v03/dagger_evaluate.py:76` — `run`.
- `research/flynav_v03/dagger_evaluate.py:113` — `timing`.

## dagger_report.py

- `research/flynav_v03/dagger_report.py:26` — `read_rows`.
- `research/flynav_v03/dagger_report.py:30` — `number`.
- `research/flynav_v03/dagger_report.py:35` — `average`.
- `research/flynav_v03/dagger_report.py:40` — `scene_values`.
- `research/flynav_v03/dagger_report.py:46` — `interval`.
- `research/flynav_v03/dagger_report.py:52` — `paired`.
- `research/flynav_v03/dagger_report.py:60` — `percent`.
- `research/flynav_v03/dagger_report.py:63` — `difference_text`.
- `research/flynav_v03/dagger_report.py:67` — `table`.
- `research/flynav_v03/dagger_report.py:72` — `learning_curves`.
- `research/flynav_v03/dagger_report.py:108` — `trajectory_examples`.
- `research/flynav_v03/dagger_report.py:141` — `query_distributions`.
- `research/flynav_v03/dagger_report.py:163` — `static_turn_success`.
- `research/flynav_v03/dagger_report.py:188` — `generate`.

## dagger_run.py

- `research/flynav_v03/dagger_run.py:22` — `initialize`.
- `research/flynav_v03/dagger_run.py:39` — `append_queries`.
- `research/flynav_v03/dagger_run.py:48` — `checkpoint`.
- `research/flynav_v03/dagger_run.py:54` — `initial_pose`.
- `research/flynav_v03/dagger_run.py:60` — `validate`.
- `research/flynav_v03/dagger_run.py:83` — `run_seed`.
- `research/flynav_v03/dagger_run.py:161` — `main`.

## dagger_tests.py

- `research/flynav_v03/dagger_tests.py:13` — `ConstantStudent`.
- `research/flynav_v03/dagger_tests.py:14` — `ConstantStudent.__call__`.
- `research/flynav_v03/dagger_tests.py:19` — `DaggerChecks`.
- `research/flynav_v03/dagger_tests.py:20` — `DaggerChecks.world`.
- `research/flynav_v03/dagger_tests.py:23` — `DaggerChecks.test_expert_labels_do_not_control_pure_student_and_queue_is_aligned`.
- `research/flynav_v03/dagger_tests.py:36` — `DaggerChecks.test_exact_label_cap_and_padded_axis`.
- `research/flynav_v03/dagger_tests.py:43` — `DaggerChecks.test_sampled_prefix_has_no_future_input_and_split_sets_are_disjoint`.

## dagger_train.py

- `research/flynav_v03/dagger_train.py:10` — `original_bank`.
- `research/flynav_v03/dagger_train.py:19` — `sample_batch`.
- `research/flynav_v03/dagger_train.py:38` — `prepare`.
- `research/flynav_v03/dagger_train.py:44` — `fit`.
- `research/flynav_v03/dagger_train.py:68` — `validation_key`.

## dopamine.py

- `research/flynav_v03/dopamine.py:12` — `observation_vector`.
- `research/flynav_v03/dopamine.py:20` — `DopamineMemory`.
- `research/flynav_v03/dopamine.py:26` — `DopamineMemory.__init__`.
- `research/flynav_v03/dopamine.py:42` — `DopamineMemory.reset_episode`.
- `research/flynav_v03/dopamine.py:48` — `DopamineMemory.encode`.
- `research/flynav_v03/dopamine.py:58` — `DopamineMemory.readout`.
- `research/flynav_v03/dopamine.py:62` — `DopamineMemory.decide`.
- `research/flynav_v03/dopamine.py:82` — `DopamineMemory.trace`.
- `research/flynav_v03/dopamine.py:87` — `DopamineMemory.event`.
- `research/flynav_v03/dopamine.py:92` — `DopamineMemory.update`.
- `research/flynav_v03/dopamine.py:105` — `DopamineMemory.deliver`.
- `research/flynav_v03/dopamine.py:113` — `DopamineMemory.terminal_feedback`.
- `research/flynav_v03/dopamine.py:123` — `DopamineMemory.save`.
- `research/flynav_v03/dopamine.py:130` — `DopamineMemory.load`.
- `research/flynav_v03/dopamine.py:140` — `replay_controls`.

## dopamine_run.py

- `research/flynav_v03/dopamine_run.py:16` — `dump`.
- `research/flynav_v03/dopamine_run.py:20` — `rollout`.
- `research/flynav_v03/dopamine_run.py:95` — `run`.

## evaluate.py

- `research/flynav_v03/evaluate.py:15` — `load_network`.
- `research/flynav_v03/evaluate.py:23` — `episode`.
- `research/flynav_v03/evaluate.py:86` — `run`.

## experiment.py

- `research/flynav_v03/experiment.py:25` — `save_json`.
- `research/flynav_v03/experiment.py:34` — `initialize`.
- `research/flynav_v03/experiment.py:52` — `extract_risk`.
- `research/flynav_v03/experiment.py:95` — `tensors`.
- `research/flynav_v03/experiment.py:100` — `fit_risk`.
- `research/flynav_v03/experiment.py:170` — `collect_policy`.
- `research/flynav_v03/experiment.py:214` — `fit_policy`.
- `research/flynav_v03/experiment.py:265` — `main`.

## features.py

- `research/flynav_v03/features.py:13` — `assets`.
- `research/flynav_v03/features.py:19` — `Frontend`.
- `research/flynav_v03/features.py:21` — `Frontend.__init__`.
- `research/flynav_v03/features.py:29` — `Frontend.reset`.
- `research/flynav_v03/features.py:33` — `Frontend.step`.
- `research/flynav_v03/features.py:69` — `stack_records`.

## formal.py

- `research/flynav_v03/formal.py:19` — `save_rows`.
- `research/flynav_v03/formal.py:24` — `initialize`.
- `research/flynav_v03/formal.py:32` — `cue_vector`.
- `research/flynav_v03/formal.py:39` — `conditioning`.
- `research/flynav_v03/formal.py:77` — `matched_gradient`.
- `research/flynav_v03/formal.py:107` — `train`.
- `research/flynav_v03/formal.py:152` — `evaluate`.
- `research/flynav_v03/formal.py:181` — `rollout_variant`.
- `research/flynav_v03/formal.py:197` — `main`.

## goal_only.py

- `research/flynav_v03/goal_only.py:10` — `run`.

## legacy.py

- `research/flynav_v03/legacy.py:8` — `fit_spatial`.

## model.py

- `research/flynav_v03/model.py:9` — `positive`.
- `research/flynav_v03/model.py:13` — `causal_filter`.
- `research/flynav_v03/model.py:22` — `LC4Branch`.
- `research/flynav_v03/model.py:23` — `LC4Branch.__init__`.
- `research/flynav_v03/model.py:52` — `LC4Branch.kernel`.
- `research/flynav_v03/model.py:61` — `LC4Branch.regularizer`.
- `research/flynav_v03/model.py:66` — `LC4Branch.forward`.
- `research/flynav_v03/model.py:81` — `LocalBranch`.
- `research/flynav_v03/model.py:82` — `LocalBranch.__init__`.
- `research/flynav_v03/model.py:96` — `LocalBranch.forward`.
- `research/flynav_v03/model.py:112` — `FlyNav`.
- `research/flynav_v03/model.py:113` — `FlyNav.__init__`.
- `research/flynav_v03/model.py:133` — `FlyNav.fit_scaler`.
- `research/flynav_v03/model.py:139` — `FlyNav.representation`.
- `research/flynav_v03/model.py:162` — `FlyNav.forward`.
- `research/flynav_v03/model.py:172` — `FlyNav.counts`.

## parallel_evaluate.py

- `research/flynav_v03/parallel_evaluate.py:16` — `read`.
- `research/flynav_v03/parallel_evaluate.py:21` — `key`.
- `research/flynav_v03/parallel_evaluate.py:24` — `worker`.
- `research/flynav_v03/parallel_evaluate.py:45` — `run`.
- `research/flynav_v03/parallel_evaluate.py:68` — `timing`.

## recovery_data.py

- `research/flynav_v03/recovery_data.py:20` — `geometry`.
- `research/flynav_v03/recovery_data.py:26` — `classify`.
- `research/flynav_v03/recovery_data.py:41` — `initialize`.
- `research/flynav_v03/recovery_data.py:64` — `metadata_arrays`.
- `research/flynav_v03/recovery_data.py:70` — `index_episode`.
- `research/flynav_v03/recovery_data.py:94` — `build_legacy`.
- `research/flynav_v03/recovery_data.py:120` — `coverage`.
- `research/flynav_v03/recovery_data.py:129` — `probe_candidates`.
- `research/flynav_v03/recovery_data.py:151` — `build`.
- `research/flynav_v03/recovery_data.py:178` — `load_pool`.

## recovery_evaluate.py

- `research/flynav_v03/recovery_evaluate.py:18` — `snapshot_job`.
- `research/flynav_v03/recovery_evaluate.py:34` — `build_bank`.
- `research/flynav_v03/recovery_evaluate.py:55` — `evaluate_job`.
- `research/flynav_v03/recovery_evaluate.py:89` — `evaluate`.
- `research/flynav_v03/recovery_evaluate.py:109` — `timing`.

## recovery_report.py

- `research/flynav_v03/recovery_report.py:21` — `percent`.
- `research/flynav_v03/recovery_report.py:25` — `label`.
- `research/flynav_v03/recovery_report.py:29` — `summary_row`.
- `research/flynav_v03/recovery_report.py:48` — `comparisons`.
- `research/flynav_v03/recovery_report.py:58` — `training_artifacts`.
- `research/flynav_v03/recovery_report.py:82` — `sampling_artifacts`.
- `research/flynav_v03/recovery_report.py:116` — `examples`.
- `research/flynav_v03/recovery_report.py:158` — `fmt`.
- `research/flynav_v03/recovery_report.py:161` — `generate`.

## recovery_tests.py

- `research/flynav_v03/recovery_tests.py:16` — `RecoveryChecks`.
- `research/flynav_v03/recovery_tests.py:17` — `RecoveryChecks.config`.
- `research/flynav_v03/recovery_tests.py:19` — `RecoveryChecks.test_recovery_priority_and_full_history_requirement`.
- `research/flynav_v03/recovery_tests.py:30` — `RecoveryChecks.test_recovery_quota_and_finite_repetition_caps`.
- `research/flynav_v03/recovery_tests.py:51` — `RecoveryChecks.test_metadata_excluded_from_policy_and_prefix_censored`.
- `research/flynav_v03/recovery_tests.py:58` — `RecoveryChecks.test_snapshot_restores_noise_flow_history_and_action_queue`.
- `research/flynav_v03/recovery_tests.py:71` — `RecoveryChecks.test_full_rollout_preserves_existing_student_execution`.

## recovery_train.py

- `research/flynav_v03/recovery_train.py:22` — `make_plan`.
- `research/flynav_v03/recovery_train.py:92` — `plans`.
- `research/flynav_v03/recovery_train.py:117` — `tensors`.
- `research/flynav_v03/recovery_train.py:126` — `validate`.
- `research/flynav_v03/recovery_train.py:136` — `train_seed`.
- `research/flynav_v03/recovery_train.py:176` — `train`.

## recovery_world.py

- `research/flynav_v03/recovery_world.py:11` — `capture`.
- `research/flynav_v03/recovery_world.py:23` — `restore`.
- `research/flynav_v03/recovery_world.py:34` — `observe`.
- `research/flynav_v03/recovery_world.py:44` — `find_snapshot`.
- `research/flynav_v03/recovery_world.py:66` — `rollout`.
- `research/flynav_v03/recovery_world.py:117` — `offline_agreement`.

## report.py

- `research/flynav_v03/report.py:16` — `read_rows`.
- `research/flynav_v03/report.py:20` — `summarize`.
- `research/flynav_v03/report.py:33` — `risk_comparisons`.
- `research/flynav_v03/report.py:51` — `risk_diagnostics`.
- `research/flynav_v03/report.py:79` — `supplemental`.
- `research/flynav_v03/report.py:118` — `generate`.

## statistics.py

- `research/flynav_v03/statistics.py:5` — `paired_scene_interval`.

## test_dopamine.py

- `research/flynav_v03/test_dopamine.py:9` — `DopamineChecks`.
- `research/flynav_v03/test_dopamine.py:10` — `DopamineChecks.config`.
- `research/flynav_v03/test_dopamine.py:13` — `DopamineChecks.test_paired_specificity_no_us_and_backward`.
- `research/flynav_v03/test_dopamine.py:27` — `DopamineChecks.test_terminal_pulse_reset_and_frozen`.
- `research/flynav_v03/test_dopamine.py:38` — `DopamineChecks.test_equal_dose_replay_and_roundtrip`.

## test_v03.py

- `research/flynav_v03/test_v03.py:10` — `Checks`.
- `research/flynav_v03/test_v03.py:12` — `Checks.setUpClass`.
- `research/flynav_v03/test_v03.py:26` — `Checks.test_real_axes_and_cached_projection`.
- `research/flynav_v03/test_v03.py:34` — `Checks.test_gradients_and_support`.
- `research/flynav_v03/test_v03.py:47` — `Checks.test_shapes_causal_prefix_and_seed`.
- `research/flynav_v03/test_v03.py:60` — `Checks.test_world_contact_and_delay`.
- `research/flynav_v03/test_v03.py:73` — `Checks.test_scrambled_cache_and_budget`.
- `research/flynav_v03/test_v03.py:81` — `Checks.test_direction_scramble_changes_support_not_arm_labels`.
- `research/flynav_v03/test_v03.py:88` — `Checks.test_teacher_stops_prediction_at_goal`.

## world.py

- `research/flynav_v03/world.py:10` — `make_scene`.
- `research/flynav_v03/world.py:24` — `World`.
- `research/flynav_v03/world.py:25` — `World.__init__`.
- `research/flynav_v03/world.py:43` — `World.context`.
- `research/flynav_v03/world.py:48` — `World.render`.
- `research/flynav_v03/world.py:86` — `World.collision_horizon`.
- `research/flynav_v03/world.py:95` — `World.step`.
- `research/flynav_v03/world.py:123` — `World.teacher`.

## Dynamic Obstacle Curriculum DAgger implementation

库：dynamic_world（生成器/连续物理/预测教师）、dynamic_run（闸门/冻结/预算训练/rollout）；CLI：dynamic_evaluate（封存评价/离线诊断/引用成本）、dynamic_pipeline（阶段编排）、dynamic_report（统计和图表）；专项检查dynamic_tests。dynamic_next_steps.md是结果后的研究判断，不是已运行实验。

### dynamic_evaluate.py
- `research/flynav_v03/dynamic_evaluate.py:17` — `annotate_waits`
- `research/flynav_v03/dynamic_evaluate.py:34` — `evaluate_job`
- `research/flynav_v03/dynamic_evaluate.py:65` — `evaluate`
- `research/flynav_v03/dynamic_evaluate.py:103` — `timing`

### dynamic_pipeline.py
- `research/flynav_v03/dynamic_pipeline.py:9` — `run`

### dynamic_report.py
- `research/flynav_v03/dynamic_report.py:20` — `rows`
- `research/flynav_v03/dynamic_report.py:25` — `aliases`
- `research/flynav_v03/dynamic_report.py:29` — `trace_path`
- `research/flynav_v03/dynamic_report.py:34` — `num`
- `research/flynav_v03/dynamic_report.py:39` — `avg`
- `research/flynav_v03/dynamic_report.py:43` — `world_values`
- `research/flynav_v03/dynamic_report.py:50` — `paired`
- `research/flynav_v03/dynamic_report.py:58` — `pretty`
- `research/flynav_v03/dynamic_report.py:62` — `pct`
- `research/flynav_v03/dynamic_report.py:65` — `ci_text`
- `research/flynav_v03/dynamic_report.py:68` — `table`
- `research/flynav_v03/dynamic_report.py:72` — `aggregate`
- `research/flynav_v03/dynamic_report.py:84` — `training`
- `research/flynav_v03/dynamic_report.py:144` — `motion_diagnostics`
- `research/flynav_v03/dynamic_report.py:184` — `examples`
- `research/flynav_v03/dynamic_report.py:254` — `motion_figure`
- `research/flynav_v03/dynamic_report.py:279` — `report`

### dynamic_run.py
- `research/flynav_v03/dynamic_run.py:26` — `read`
- `research/flynav_v03/dynamic_run.py:30` — `initialize`
- `research/flynav_v03/dynamic_run.py:72` — `snapshot`
- `research/flynav_v03/dynamic_run.py:77` — `gate`
- `research/flynav_v03/dynamic_run.py:105` — `freeze`
- `research/flynav_v03/dynamic_run.py:131` — `collect_block`
- `research/flynav_v03/dynamic_run.py:159` — `rollout`
- `research/flynav_v03/dynamic_run.py:222` — `without_motion`
- `research/flynav_v03/dynamic_run.py:227` — `validation`
- `research/flynav_v03/dynamic_run.py:235` — `train_arm_seed`
- `research/flynav_v03/dynamic_run.py:282` — `train`

### dynamic_tests.py
- `research/flynav_v03/dynamic_tests.py:14` — `DynamicContracts`
  - `research/flynav_v03/dynamic_tests.py:15` — `DynamicContracts.test_static_robot_delay_and_swept_physics_match`
  - `research/flynav_v03/dynamic_tests.py:25` — `DynamicContracts.test_bounded_continuous_obstacles_and_no_contact_yield`
  - `research/flynav_v03/dynamic_tests.py:39` — `DynamicContracts.test_motion_pair_same_current_picture_distinct_past`
  - `research/flynav_v03/dynamic_tests.py:53` — `DynamicContracts.test_legal_motion_removal_keeps_observations`
  - `research/flynav_v03/dynamic_tests.py:59` — `DynamicContracts.test_real_feature_collection_exact_budgets_and_identity`

### dynamic_world.py
- `research/flynav_v03/dynamic_world.py:9` — `make_dynamic_scene`
- `research/flynav_v03/dynamic_world.py:52` — `DynamicWorld`
  - `research/flynav_v03/dynamic_world.py:54` — `DynamicWorld.__init__`
  - `research/flynav_v03/dynamic_world.py:73` — `DynamicWorld.obstacle_increment`
  - `research/flynav_v03/dynamic_world.py:89` — `DynamicWorld.step`
  - `research/flynav_v03/dynamic_world.py:108` — `DynamicWorld.teacher`

## Engineering repair implementation

Runtime observations are camera/mask and own robot/goal/control state. Geometric truth stays in collection supervision and evaluation. Current source entry points:


### engineer_vision.py

- `engineer_vision.py:13 MotionVision`
- `engineer_vision.py:14 MotionVision.__init__`
- `engineer_vision.py:19 MotionVision.reset`
- `engineer_vision.py:25 MotionVision.detect`
- `engineer_vision.py:48 MotionVision.step`

### engineer_candidates.py

- `engineer_candidates.py:6 candidate_features`

### engineer_model.py

- `engineer_model.py:9 EngineeringPolicy`
- `engineer_model.py:10 EngineeringPolicy.__init__`
- `engineer_model.py:23 EngineeringPolicy.forward`
- `engineer_model.py:32 EngineeringPolicy.act`
- `engineer_model.py:39 PredictivePolicy`
- `engineer_model.py:44 PredictivePolicy.__init__`
- `engineer_model.py:51 PredictivePolicy.forward`
- `engineer_model.py:61 PredictivePolicy.act`
- `engineer_model.py:69 SafetyPolicy`
- `engineer_model.py:71 SafetyPolicy.__init__`
- `engineer_model.py:75 SafetyPolicy.forward`

### engineer_run.py

- `engineer_run.py:21 read`
- `engineer_run.py:23 write`
- `engineer_run.py:26 save_rows`
- `engineer_run.py:30 scenes`
- `engineer_run.py:33 initialize`
- `engineer_run.py:44 teacher_targets`
- `engineer_run.py:70 observation`
- `engineer_run.py:78 load_model`
- `engineer_run.py:82 rollout`
- `engineer_run.py:100 collect_job`
- `engineer_run.py:110 collect`
- `engineer_run.py:125 dataset`
- `engineer_run.py:132 train`
- `engineer_run.py:187 eval_job`
- `engineer_run.py:211 evaluate`
- `engineer_run.py:239 main`

### engineer_report.py

- `engineer_report.py:15 rows`
- `engineer_report.py:18 mean`
- `engineer_report.py:20 summarize`
- `engineer_report.py:25 paired`
- `engineer_report.py:37 main`

### engineer_tests.py

- `engineer_tests.py:12 EngineeringChecks`
- `engineer_tests.py:13 EngineeringChecks.test_large_motion`
- `engineer_tests.py:22 EngineeringChecks.test_teacher_and_controls`
- `engineer_tests.py:30 EngineeringChecks.test_stop_preserves_history`
- `engineer_tests.py:36 EngineeringChecks.test_rotation_compensation`
