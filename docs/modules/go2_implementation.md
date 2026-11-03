# Current S/P / Go2 implementation index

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
