> 本批已完成50拟合、27600主测试回合（552配对场景/108基础情境）。请结合[科研判断](interpretation.md)阅读：下表为全腿tau=.085的高需求条件；匹配旧每腿执行器分布时roles89.7%、C/A85%。主要坐标增量区间仍含零，不能写为稳定的独特Bio优势。全部失败、五种子分布、阈值敏感性和机制对照均保留。
# Five-seed replication: actual synthetic results

2026-11-02. Planar, externally height-constrained mechanics; no quadruped/hardware transfer executed.

50 fits, 36000 individual optimizer updates; five independent initialization/sampling seeds.
Development plateau rule satisfied: True. A finite-budget rule, not global convergence proof.
Primary condition: requested .18 m/s, actuator tau .085 s, 60 paired physical worlds. Final1.5s heading MAE <= .15rad and speed MAE <= .03m/s.

| Method | High/slow fraction | Across-seed SD | Min seed | Heading MAE rad | Speed MAE m/s |
|---|---:|---:|---:|---:|---:|
| roles | 0.6133 | 0.3794 | 0.1167 | 0.00782 | 0.02745 |
| generic | 0.2800 | 0.4382 | 0.0000 | 0.07247 | 0.03495 |
| roles_ff | 0.0000 | 0.0000 | 0.0000 | 0.00889 | 0.03876 |
| functional_ff | 0.2267 | 0.3320 | 0.0000 | 0.00828 | 0.03701 |
| generic_ff | 0.0000 | 0.0000 | 0.0000 | 0.03079 | 0.04815 |
| no_local | 0.2467 | 0.2203 | 0.0000 | 0.01151 | 0.03236 |
| ca | 0.4867 | 0.4645 | 0.0000 | 0.02847 | 0.03068 |
| central | 0.0000 | 0.0000 | 0.0000 | 0.02502 | 0.03811 |
| functional_state | 0.1533 | 0.3063 | 0.0000 | 0.00665 | 0.03461 |
| generic_state | 0.0000 | 0.0000 | 0.0000 | 0.04365 | 0.04943 |

![Learning, primary fits and persistent contact](replication_results.png)

See interpretation.md for scientific conclusions. comparisons.csv contains five predefined main contrasts at99% confidence and secondary95% interactions, using paired seed/base-world resampling. Contrast4 is functional_state minus generic_state; contrast5 repeats roles minus generic under the prior per-leg slow-actuator distribution. by_seed/tails/tolerances/by_speed retain tradeoffs and variation.

Input coordinate priors, feedforward replacements and no-local observations are distinct comparisons. Acute interventions are separate from retrained ablations. Tests were generated only after final freezing; old opened datasets were not reused.
