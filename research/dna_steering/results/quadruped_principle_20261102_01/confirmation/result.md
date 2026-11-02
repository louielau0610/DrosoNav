# Stability study: actual independent simulation results

4 methods ×5 initialization/sampling seeds; 360 updates each. Synthetic planar 4-leg plant, not a balance/hardware experiment.

## High demand .18 m/s, uniform tau .085 s

| method | speed_MAE | heading_MAE | pass_percent | seed_pass_range | worst_seed_speed | achieved |
|---|---|---|---|---|---|---|
| covered_roles | 0.02238 | 0.01646 | 94.2 | 79.2–100.0 | 0.02750 | 0.15877 |
| covered_ca | 0.00857 | 0.03920 | 100.0 | 100.0–100.0 | 0.01457 | 0.17597 |
| covered_functional_state | 0.01703 | 0.01858 | 95.4 | 77.1–100.0 | 0.02669 | 0.16402 |
| covered_generic_state | 0.02268 | 0.14817 | 61.7 | 25.0–100.0 | 0.03073 | 0.15776 |

All episode metrics, seed summaries, budget curves, failures, trajectories and sensitivity results are retained beside this report. Independent confirmation data were generated after freeze; no post-test training.
