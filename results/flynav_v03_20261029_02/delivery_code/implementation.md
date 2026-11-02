# FlyNav v0.3 implementation index

Current actual definitions; historical experiments and initial snapshots remain unchanged.

## balance.py

- `research/flynav_v03/balance.py:16` — `head_inputs`.
- `research/flynav_v03/balance.py:22` — `train`.

## balance_report.py

- `research/flynav_v03/balance_report.py:15` — `deployment_cost`.
- `research/flynav_v03/balance_report.py:35` — `generate`.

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

## report.py

- `research/flynav_v03/report.py:16` — `read_rows`.
- `research/flynav_v03/report.py:20` — `summarize`.
- `research/flynav_v03/report.py:33` — `risk_comparisons`.
- `research/flynav_v03/report.py:51` — `risk_diagnostics`.
- `research/flynav_v03/report.py:79` — `supplemental`.
- `research/flynav_v03/report.py:118` — `generate`.

## statistics.py

- `research/flynav_v03/statistics.py:5` — `paired_scene_interval`.

## world.py

- `research/flynav_v03/world.py:10` — `make_scene`.
- `research/flynav_v03/world.py:24` — `World`.
- `research/flynav_v03/world.py:25` — `World.__init__`.
- `research/flynav_v03/world.py:43` — `World.context`.
- `research/flynav_v03/world.py:48` — `World.render`.
- `research/flynav_v03/world.py:86` — `World.collision_horizon`.
- `research/flynav_v03/world.py:95` — `World.step`.
- `research/flynav_v03/world.py:123` — `World.teacher`.

## Data and result contracts

- `formal_protocol.md`: first frozen budget, teacher revision and control exposure.
- `balance_protocol.md`: one fixed head continuation, new scene range and post-hoc GoalOnly.
- `experiment.py`: grouped causal risk data and actual fitting/BC collection.
- `formal.py`: image conditioning, online local plasticity, replay controls and same-data gradient reference.
- `balance.py`: readout continuation; source dataset remains fixed, feature contract checked.
- `parallel_evaluate.py`: seed/model processes, resumable rows, parent aliases use saved architecture, timing replay separate.
- `report.py` / `balance_report.py`: read saved outputs only; plots/statistics do not retrain.
- `goal_only.py`: post-hoc deterministic contribution control.
- `results/*/code/` initial source; `delivery_code/` final source; JSON configurations, PT/NPZ weights, CSV predictions and JSON trajectories.
- Deployment complexity distinguishes output-relevant weights, registered module parameters and fixed buffer metadata.
