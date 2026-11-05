# E5????

[????](../../research/dna_steering/e5_results.md) | [??](../../research/dna_steering/e5_handoff.md) | [??](../../research/dna_steering/e5_protocol.md) | [??](e5_principles.md)

E5??????????????????????????????????????

| ??:??? | ?? |
|---|---|
| research/dna_steering/go2/e5_analysis.py:13 | paired?paired |
| research/dna_steering/go2/e5_analysis.py:28 | analyze_control?analyze_control |
| research/dna_steering/go2/e5_control.py:15 | RecruitmentPolicy?Reconsider bounded recruitment every 100ms; observe/record actual own output every 20ms. |
| research/dna_steering/go2/e5_control.py:17 | RecruitmentPolicy.__init__ |
| research/dna_steering/go2/e5_control.py:32 | RecruitmentPolicy.reset |
| research/dna_steering/go2/e5_control.py:37 | RecruitmentPolicy.__call__ |
| research/dna_steering/go2/e5_control.py:62 | rollout?rollout |
| research/dna_steering/go2/e5_control.py:96 | control_worker?control_worker |
| research/dna_steering/go2/e5_control.py:105 | evaluate?evaluate |
| research/dna_steering/go2/e5_decision.py:12 | fit_decisions?Expected physical regret plus soft cost labels; final weights, fixed small MLP. |
| research/dna_steering/go2/e5_decision.py:68 | reuse_e4?reuse_e4 |
| research/dna_steering/go2/e5_recruitment.py:18 | coordinated_offsets?Every candidate assumes a hypothetical leg/channel; no true fault enters this library. |
| research/dna_steering/go2/e5_recruitment.py:33 | worlds?worlds |
| research/dna_steering/go2/e5_recruitment.py:45 | feature_set?Only deployment observations and own past commands; histories exclude current action. |
| research/dna_steering/go2/e5_recruitment.py:65 | collect_anchors?collect_anchors |
| research/dna_steering/go2/e5_recruitment.py:85 | branch_worker?branch_worker |
| research/dna_steering/go2/e5_recruitment.py:115 | collect_branches?collect_branches |
| research/dna_steering/go2/e5_recruitment.py:146 | load_branches?load_branches |
| research/dna_steering/go2/e5_run.py:7 | main?main |
| research/dna_steering/go2/e5_study.py:12 | world_boot?world_boot |
| research/dna_steering/go2/e5_study.py:20 | analyze?analyze |

?????e5_decision??E4???e5_run branches/fit/control??????e5_analysis --out <????>?e5_study????????
???????????argmax?????mean/std/w1/b1/w2/b2????MSE????argmin???
