# FlyNav v0.3 implementation index

Research-only libraries and CLI entry points. Historical inputs/results and production controllers are unchanged.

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
- `research/flynav_v03/dopamine_run.py:73` — `run`.

## evaluate.py

- `research/flynav_v03/evaluate.py:15` — `load_network`.
- `research/flynav_v03/evaluate.py:23` — `episode`.
- `research/flynav_v03/evaluate.py:83` — `run`.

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

## Data contracts and generated outputs

- `features.py`: one image stream; cached Kz and pre-pooling directional controls; no geometry/labels accepted.
- `experiment.py`: grouped extraction, risk/policy training, complete weight files, validation selection and explicit stages.
- `evaluate.py`: camera-array-to-command timing, delayed/executed/measured commands and independent episodes.
- `dopamine.py`: NumPy-only local plasticity; readout, trace, outcome and update remain separate.
- `dopamine_run.py`: executed-action credit, terminal pulse delivery, frozen evaluation and replay records.
- `statistics.py`: caller filters stage/condition; seeds average within scene before paired bootstrap.
- `legacy.py`: inherited model/objective with explicit iteration budget and solver status; no claim of matched supervision.
- `test_v03.py`, `test_dopamine.py`: focused implementation checks, not scientific performance endpoints.
- `config.json`, `dopamine_config.json`: engineering defaults, not measured biological constants.
- `results/flynav_v03_20261029_smoke/`: initial gradient development artifacts; see report for revisions and incomplete curve summary.
- `results/flynav_v03_dopamine_20261029_smoke02/`: latest executed non-gradient smoke, weights, raw trajectories, replay controls and report.
- `sol_high_handoff.md`: exact scope, commands, remaining execution/analysis and interpretation boundaries.
