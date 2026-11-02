# Coordination stage one: actual synthetic results

2026-11-02. Reduced planar mechanics; not hardware or 3-D balance validation.

Reachability: 100.0% of 15 sampled targets, 120 privileged trajectory updates. This is constructive sample evidence, not universal reachability.
Objective selected on new development data: normalized; development means {'legacy': 12.235664903870202, 'normalized': 11.81743721262319}.
Comparison: 10 retained model labels, 4320 actually executed updates, 2250 test episodes, 225 independent worlds.
Neural-network development plateau rule satisfied: True. Allocation remains a restricted 240-update reference. The pre-test budget amendment is documented in execution_amendments.md; this rule is not proof of global convergence.

Primary endpoint: final 1.5 s heading MAE <= .15 rad AND speed MAE <= .03 m/s. Full episode metrics, achieved speed and work are retained.

| Shift | Method | Joint late fraction | Heading MAE rad | Speed MAE m/s | Work proxy J |
|---|---|---:|---:|---:|---:|
| combined | allocation | 0.0000 | 0.64992 | 0.05367 | 1.1780 |
| combined | ca | 0.8333 | 0.04529 | 0.01925 | 0.7664 |
| combined | central | 0.8000 | 0.03001 | 0.02077 | 1.0655 |
| combined | generic | 0.9222 | 0.02471 | 0.01629 | 1.0290 |
| combined | roles | 0.9889 | 0.02067 | 0.01789 | 0.7439 |
| contact | allocation | 0.0222 | 0.57836 | 0.06981 | 1.1600 |
| contact | ca | 1.0000 | 0.01958 | 0.00584 | 1.1570 |
| contact | central | 1.0000 | 0.01826 | 0.00733 | 2.0977 |
| contact | generic | 1.0000 | 0.01376 | 0.00982 | 1.7424 |
| contact | roles | 1.0000 | 0.01479 | 0.01042 | 1.0917 |
| friction | allocation | 0.0000 | 0.62795 | 0.06751 | 1.1803 |
| friction | ca | 0.9778 | 0.02553 | 0.00572 | 1.0217 |
| friction | central | 1.0000 | 0.02029 | 0.00743 | 1.8423 |
| friction | generic | 0.9444 | 0.02637 | 0.01148 | 1.5477 |
| friction | roles | 1.0000 | 0.01665 | 0.00970 | 0.9511 |
| id | allocation | 0.0000 | 0.56382 | 0.07079 | 1.1410 |
| id | ca | 1.0000 | 0.02228 | 0.00525 | 1.1590 |
| id | central | 1.0000 | 0.01679 | 0.00633 | 2.1653 |
| id | generic | 0.9667 | 0.01778 | 0.01133 | 1.7811 |
| id | roles | 1.0000 | 0.01494 | 0.00916 | 1.0908 |
| servo | allocation | 0.0000 | 0.63457 | 0.05423 | 1.2271 |
| servo | ca | 0.7889 | 0.04033 | 0.01986 | 0.8543 |
| servo | central | 0.7667 | 0.02529 | 0.02112 | 1.2271 |
| servo | generic | 0.8333 | 0.01540 | 0.01664 | 1.1727 |
| servo | roles | 1.0000 | 0.01581 | 0.01656 | 0.8194 |

![Learning, achieved speed and joint tolerances](coordination_results.png)

See interpretation.md for scientific judgment. summary.csv/metrics.csv contain raw-unit results; by_speed.csv and by_seed.csv retain demand and fitted-seed variation; paired.csv is descriptive two-seed/world resampling, without multiplicity correction.

The four-gain allocator starts identically in both seed labels: its two fits are deterministic replications, not independent randomized initializations. It uses a nominal linear force approximation and 12 projected-gradient iterations, not exact QP or MPC.

Functional-coordinate replay reuses roles weights; it is not another fit. Demand interventions use 8 separate worlds and are not merged into the main independent test count.
