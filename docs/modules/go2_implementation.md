# Current S/P / Go2 implementation index

E3 transient fault/recovery and finite adaptation remain isolated in `go2/e3_*.py`; see [implementation](e3_implementation.md), [principles](e3_principles.md), and [final results](../../research/dna_steering/e3_control_results.md). Twenty-five adapted models and 4,608 independent confirmation episodes are complete. Calibration/recovery did not establish a stable advantage over equally adapted simpler controllers.

Current code has no dependency on retired planar, navigation or connectome modules.

| Source and line | Definition |
|---|---|
| research/dna_steering/policy.py:10 | InterfacePolicy |
| research/dna_steering/statistics.py:5 | interval |
| research/dna_steering/go2/control.py:16 | Settings |
| research/dna_steering/go2/control.py:31 | make_model |
| research/dna_steering/go2/control.py:51 | ik |
| research/dna_steering/go2/control.py:65 | rpy |
| research/dna_steering/go2/control.py:71 | Go2Plant |
| research/dna_steering/go2/control.py:187 | ReferencePolicy |
| research/dna_steering/go2/run.py:14 | targets |
| research/dna_steering/go2/run.py:24 | policy_activity |
| research/dna_steering/go2/run.py:33 | episode |
| research/dna_steering/go2/run.py:117 | ik_check |
| research/dna_steering/go2/run.py:129 | main |
| research/dna_steering/go2/experiment.py:24 | save |
| research/dna_steering/go2/experiment.py:28 | cases |
| research/dna_steering/go2/experiment.py:41 | physical |
| research/dna_steering/go2/experiment.py:49 | initialize |
| research/dna_steering/go2/experiment.py:75 | device_model |
| research/dna_steering/go2/experiment.py:81 | supervised_loss |
| research/dna_steering/go2/experiment.py:94 | benchmark |
| research/dna_steering/go2/experiment.py:117 | bootstrap |
| research/dna_steering/go2/experiment.py:147 | load_nn |
| research/dna_steering/go2/experiment.py:154 | score_cases |
| research/dna_steering/go2/experiment.py:158 | search_one |
| research/dna_steering/go2/experiment.py:205 | confirmation_cases |
| research/dna_steering/go2/experiment.py:220 | confirm_fit |
| research/dna_steering/go2/experiment.py:235 | confirm |
| research/dna_steering/go2/experiment.py:260 | report |
| research/dna_steering/go2/experiment.py:288 | main |
| research/dna_steering/go2/replay.py:13 | ContactRecorder |
| research/dna_steering/go2/replay.py:37 | main |

The policy preserves the nine frozen models and exposes functional/generic recurrent, C/A and full-state feedforward comparisons in the same S/P domain. Go2 control and experiment behavior is unchanged by extraction.

Run commands and interfaces: [Go2 README](../../research/dna_steering/go2/README.md). Physics boundaries: [principles](go2_principles.md).

## E0 implementation index

The original policy, physics and low-level code above remain unchanged. Start with [E0 handoff](../../research/dna_steering/e0_handoff.md); training details are in [implementation](../../research/dna_steering/e0_implementation.md).

| Source and line | Definition |
|---|---|
| research/dna_steering/go2/e0_analysis.py:24 | save |
| research/dna_steering/go2/e0_analysis.py:28 | table |
| research/dna_steering/go2/e0_analysis.py:36 | paired_interval |
| research/dna_steering/go2/e0_analysis.py:49 | budgets |
| research/dna_steering/go2/e0_analysis.py:64 | learning_plots |
| research/dna_steering/go2/e0_analysis.py:83 | phase_plot |
| research/dna_steering/go2/e0_analysis.py:101 | response_learning_plot |
| research/dna_steering/go2/e0_analysis.py:121 | fixed_plot |
| research/dna_steering/go2/e0_analysis.py:147 | coordination_summary |
| research/dna_steering/go2/e0_analysis.py:177 | visualize |
| research/dna_steering/go2/e0_analysis.py:196 | background |
| research/dna_steering/go2/e0_analysis.py:219 | feedback_probe |
| research/dna_steering/go2/e0_analysis.py:243 | development_accounting |
| research/dna_steering/go2/e0_analysis.py:272 | analyze |
| research/dna_steering/go2/e0_models.py:14 | OrdinaryGRU |
| research/dna_steering/go2/e0_models.py:50 | model_for |
| research/dna_steering/go2/e0_models.py:59 | reset_model |
| research/dna_steering/go2/e0_models.py:66 | tensor_data |
| research/dna_steering/go2/e0_models.py:70 | sample_windows |
| research/dna_steering/go2/e0_models.py:81 | training_loss |
| research/dna_steering/go2/e0_models.py:143 | weights_numpy |
| research/dna_steering/go2/e0_reference.py:15 | gains |
| research/dna_steering/go2/e0_reference.py:18 | evaluate |
| research/dna_steering/go2/e0_reference.py:24 | tune |
| research/dna_steering/go2/e0_run.py:21 | source_archive |
| research/dna_steering/go2/e0_run.py:28 | initialize |
| research/dna_steering/go2/e0_run.py:46 | preflight |
| research/dna_steering/go2/e0_run.py:98 | develop |
| research/dna_steering/go2/e0_run.py:116 | formal |
| research/dna_steering/go2/e0_run.py:138 | finalize_training |
| research/dna_steering/go2/e0_run.py:178 | main |
| research/dna_steering/go2/e0_train.py:22 | save |
| research/dna_steering/go2/e0_train.py:29 | portable_weights |
| research/dna_steering/go2/e0_train.py:35 | collect_reference |
| research/dna_steering/go2/e0_train.py:44 | load_corpus |
| research/dna_steering/go2/e0_train.py:57 | seed_corpora |
| research/dna_steering/go2/e0_train.py:63 | supervised |
| research/dna_steering/go2/e0_train.py:124 | compute_matched_original |
| research/dna_steering/go2/e0_train.py:155 | fit_ablations |
| research/dna_steering/go2/e0_train.py:190 | search |
| research/dna_steering/go2/e0_train.py:215 | confirm |
| research/dna_steering/go2/e0_workers.py:20 | save |
| research/dna_steering/go2/e0_workers.py:24 | cached_plant |
| research/dna_steering/go2/e0_workers.py:29 | run_collection |
| research/dna_steering/go2/e0_workers.py:40 | flatten |
| research/dna_steering/go2/e0_workers.py:44 | unflatten |
| research/dna_steering/go2/e0_workers.py:50 | cost_cases |
| research/dna_steering/go2/e0_workers.py:57 | closed_loop_fit |
| research/dna_steering/go2/e0_workers.py:138 | confirm_fit |
| research/dna_steering/go2/e0_workers.py:169 | background_case |
| research/dna_steering/go2/e0_workers.py:177 | HealthyReplayPolicy |
| research/dna_steering/go2/e0_workers.py:194 | feedback_probe_case |
| research/dna_steering/go2/e0_world.py:13 | TrainingReference |
| research/dna_steering/go2/e0_world.py:29 | worlds |
| research/dna_steering/go2/e0_world.py:65 | confirmation_worlds |
| research/dna_steering/go2/e0_world.py:90 | NumpyPolicy |
| research/dna_steering/go2/e0_world.py:132 | task_metrics |
| research/dna_steering/go2/e0_world.py:219 | rollout |

## E1 yaw response repair & reachability index (Mainline)

`policy.py` and `go2/control.py` remain untouched. Start with [E1 handoff](../../research/dna_steering/e1_handoff.md) and [E1 results](../../research/dna_steering/e1_results.md).

| Source and line | Definition |
|---|---|
| research/dna_steering/go2/e1_world.py:21 | ResponsiveReferencePolicy |
| research/dna_steering/go2/e1_world.py:55 | PhaseModulatedReferencePolicy |
| research/dna_steering/go2/e1_world.py:76 | PrivilegedShootingTeacher |
| research/dna_steering/go2/e1_world.py:193 | e1_worlds |
| research/dna_steering/go2/e1_world.py:249 | e1_confirmation_worlds |
| research/dna_steering/go2/e1_world.py:279 | response_metrics |
| research/dna_steering/go2/e1_world.py:443 | e1_rollout |
| research/dna_steering/go2/e1_reachability.py:56 | reachability_worlds |
| research/dna_steering/go2/e1_reachability.py:93 | verify_stance_endpoint_theorem |
| research/dna_steering/go2/e1_reachability.py:111 | run_reachability |
| research/dna_steering/go2/e1_train.py:75 | model_for |
| research/dna_steering/go2/e1_train.py:105 | run_e1_collection |
| research/dna_steering/go2/e1_train.py:137 | collect_reference_corpora |
| research/dna_steering/go2/e1_train.py:176 | sequence_loss |
| research/dna_steering/go2/e1_train.py:225 | supervised_e1 |
| research/dna_steering/go2/e1_train.py:339 | closed_loop_e1_fit |
| research/dna_steering/go2/e1_train.py:471 | search_e1 |
| research/dna_steering/go2/e1_train.py:547 | confirm_e1 |
| research/dna_steering/go2/e1_run.py:83 | initialize |
| research/dna_steering/go2/e1_run.py:121 | preflight |
| research/dna_steering/go2/e1_run.py:170 | train_and_confirm |
| research/dna_steering/go2/e1_run.py:199 | paired_interval |
| research/dna_steering/go2/e1_run.py:225 | analyze_e1 |
| research/dna_steering/go2/e1_run.py:317 | main |

## Isolated Side-Branch index (Not merged into mainline)

Details and findings in [side-branch report](../../research/dna_steering/side_branch_yaw/REPORT.md).

| Source and line | Definition |
|---|---|
| research/dna_steering/side_branch_yaw/branch_plant.py:10 | BranchGo2Plant |
| research/dna_steering/side_branch_yaw/branch_plant.py:75 | BranchResponsivePolicy |
| research/dna_steering/side_branch_yaw/branch_probe.py:55 | run_branch_probe |

## E2 unknown single-leg efficacy adaptation & TER index (Independent research branch)

`policy.py`, `go2/control.py`, `e0_*.py`, and `e1_*.py` remain untouched. Start with [E2 handoff](../../research/dna_steering/e2_handoff.md) and [E2 results](../../research/dna_steering/e2_results.md).

| Source and line | Definition |
|---|---|
| research/dna_steering/go2/e2_world.py:21 | CausalEfficacyTracker |
| research/dna_steering/go2/e2_world.py:100 | AdaptiveEfficacyTeacher |
| research/dna_steering/go2/e2_world.py:212 | e2_worlds |
| research/dna_steering/go2/e2_world.py:279 | e2_diagnostic_worlds |
| research/dna_steering/go2/e2_world.py:309 | e2_confirmation_worlds |
| research/dna_steering/go2/e2_world.py:341 | e2_metrics |
| research/dna_steering/go2/e2_world.py:447 | e2_rollout |
| research/dna_steering/go2/e2_models.py:35 | CrossLegGRU |
| research/dna_steering/go2/e2_models.py:104 | FunctionalPooledPolicy |
| research/dna_steering/go2/e2_models.py:186 | compute_ter_features_torch |
| research/dna_steering/go2/e2_models.py:227 | TERPolicy |
| research/dna_steering/go2/e2_models.py:321 | E2NumpyPolicy |
| research/dna_steering/go2/e2_models.py:505 | make_e2_model |
| research/dna_steering/go2/e2_train.py:128 | run_stage1_probe |
| research/dna_steering/go2/e2_train.py:234 | collect_e2_reference_corpus |
| research/dna_steering/go2/e2_train.py:265 | sequence_loss_e2 |
| research/dna_steering/go2/e2_train.py:323 | supervised_e2 |
| research/dna_steering/go2/e2_train.py:406 | closed_loop_e2_fit |
| research/dna_steering/go2/e2_train.py:540 | search_e2 |
| research/dna_steering/go2/e2_train.py:617 | confirm_e2 |
| research/dna_steering/go2/e2_run.py:86 | initialize |
| research/dna_steering/go2/e2_run.py:124 | preflight |
| research/dna_steering/go2/e2_run.py:175 | train_and_confirm |
| research/dna_steering/go2/e2_run.py:223 | analyze_e2 |
