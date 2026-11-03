# Three-dimensional Go2: actual limited-budget independent results

Three methods x3 training seeds. Common goal-blind low level;1200 common demonstration fitting steps plus16 real-physics search rounds.

| condition | method | speed_MAE | heading_MAE | falls | pass_percent | actual_speed | challenge_pass |
|---|---|---|---|---|---|---|---|
| nominal | Stateful C/A | 0.01787 | 0.12470 | 0/24 | 79.2 | 0.23124 | 0.0 |
| nominal | Functional RNN | 0.01742 | 0.11580 | 0/24 | 79.2 | 0.22972 | 0.0 |
| nominal | Generic RNN | 0.01932 | 0.16469 | 0/24 | 62.5 | 0.23209 | 0.0 |
| actuator | Stateful C/A | 0.02109 | 0.10635 | 0/24 | 83.3 | 0.25071 | 12.5 |
| actuator | Functional RNN | 0.01963 | 0.09610 | 0/24 | 100.0 | 0.25061 | 25.0 |
| actuator | Generic RNN | 0.02258 | 0.13331 | 0/24 | 75.0 | 0.25519 | 0.0 |
| friction | Stateful C/A | 0.01767 | 0.12167 | 0/24 | 79.2 | 0.23242 | 4.2 |
| friction | Functional RNN | 0.01693 | 0.11199 | 0/24 | 83.3 | 0.23082 | 4.2 |
| friction | Generic RNN | 0.01908 | 0.16175 | 0/24 | 62.5 | 0.23310 | 0.0 |
| foot_slip | Stateful C/A | 0.01798 | 0.13025 | 0/24 | 79.2 | 0.23131 | 0.0 |
| foot_slip | Functional RNN | 0.01752 | 0.12009 | 0/24 | 83.3 | 0.22965 | 0.0 |
| foot_slip | Generic RNN | 0.01972 | 0.17259 | 0/24 | 54.2 | 0.23166 | 0.0 |

Units:m/s and rad. A fallen/terminated episode is a failure even if its observed heading error is small. Challenge window3.1-5s is reported separately from the final6-8s recovery window. Three-seed intervals are exploratory.
