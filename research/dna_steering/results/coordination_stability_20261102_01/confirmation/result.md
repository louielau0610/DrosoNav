# Stability study: actual independent simulation results

13 methods ×5 initialization/sampling seeds; 960 updates each. Synthetic planar 6-leg plant, not a balance/hardware experiment.

## High demand .18 m/s, uniform tau .085 s

| method | speed_MAE | heading_MAE | pass_percent | seed_pass_range | worst_seed_speed | achieved |
|---|---|---|---|---|---|---|
| nominal_roles | 0.02960 | 0.00714 | 64.6 | 0.0–100.0 | 0.04561 | 0.15085 |
| nominal_long | 0.02793 | 0.00417 | 54.6 | 0.0–100.0 | 0.03404 | 0.15242 |
| covered_roles | 0.01703 | 0.00795 | 100.0 | 100.0–100.0 | 0.02160 | 0.16517 |
| covered_long | 0.01940 | 0.00550 | 100.0 | 100.0–100.0 | 0.02356 | 0.16268 |
| covered_generic | 0.01160 | 0.03403 | 96.7 | 91.7–100.0 | 0.01442 | 0.17054 |
| covered_functional_state | 0.01029 | 0.00765 | 100.0 | 100.0–100.0 | 0.01201 | 0.17082 |
| covered_generic_state | 0.01723 | 0.08146 | 83.8 | 70.8–93.8 | 0.01906 | 0.16303 |
| covered_functional_memory | 0.00654 | 0.00372 | 100.0 | 100.0–100.0 | 0.00845 | 0.17504 |
| covered_generic_memory | 0.01164 | 0.02920 | 98.3 | 91.7–100.0 | 0.01887 | 0.17112 |
| covered_ca | 0.00585 | 0.01307 | 100.0 | 100.0–100.0 | 0.00727 | 0.17641 |
| covered_no_local | 0.01789 | 0.00856 | 100.0 | 100.0–100.0 | 0.01989 | 0.16585 |
| large_functional_state | 0.01101 | 0.00818 | 100.0 | 100.0–100.0 | 0.01399 | 0.16989 |
| large_generic_state | 0.01837 | 0.08448 | 86.2 | 75.0–97.9 | 0.02161 | 0.16188 |

## Four predefined continuous-error contrasts

Positive benefit means lower speed MAE; 98.75% seed/base paired intervals.

| intervention | reference | speed_MAE_benefit | interval |
|---|---|---|---|
| covered_functional_state | covered_generic_state | 0.00694 | [0.00581, 0.00826] |
| covered_roles | nominal_roles | 0.01258 | [0.00357, 0.02080] |
| nominal_long | nominal_roles | 0.00167 | [-0.00355, 0.00856] |
| covered_functional_memory | covered_generic_memory | 0.00510 | [0.00030, 0.01059] |

All episode metrics, seed summaries, budget curves, failures, trajectories and sensitivity results are retained beside this report. Independent confirmation data were generated after freeze; no post-test training.
