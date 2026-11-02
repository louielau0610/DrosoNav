# 工程修复与实际训练

**已完成确认。** [最终报告](../../results/flynav_v03_engineering_20261030_03/report.md)、[六份模型](../../results/flynav_v03_engineering_20261030_03/models/)、[实际命令](../../results/flynav_v03_engineering_20261030_03/execution.md)。Small/Bio三种子新测试到达均93.1%，碰撞2.8%/3.1%；基础控制已明显改善，物理候选先验与神经评分的贡献边界见报告，不直接推断LC4优势。

当前入口[engineering.md](engineering.md)，代码engineer_vision/candidates/model/run/report/tests，最终批次results/flynav_v03_engineering_20261030_03。使用金字塔光流、图像跟踪、合法自身控制状态、共享GRU和神经危险/进展评分；Small与Bio同观察同池同预算。已进入实际训练和新开发闭环，旧审计已结束。以下是历史诊断及实验。

# 独立诊断完成：先定位感知、监督与关键动作学习

[完整中文诊断](../../results/flynav_v03_diagnosis_20261030_01/report.md)审查实际权重、全部r0–r4验证、采样与已有失败；分析代码和命令见[执行记录](../../results/flynav_v03_diagnosis_20261030_01/execution.md)。没有修改本目录算法或新增训练。当前课程仍NO-GO，Bio作为未证实候选保留；后续方案需按诊断报告条件冻结，不能在旧测试调参。

# Dynamic DAgger正式完成：当前课程NO-GO

实际36模型×2048更新、180新主世界、12运动关键世界；9060真实闭环。Bio课程−混合到达−3.5个百分点[−5.6,−1.3]，所有Bio课程最终r0；Small Static55.6%到达但43.5%碰撞。[完整报告](../../results/flynav_v03_dynamic_dagger_20261030_02/report.md) · [研究判断](../../results/flynav_v03_dynamic_dagger_20261030_02/interpretation.md) · [下一步](dynamic_next_steps.md)。下列入口和命令保留，执行中措辞为历史记录。

# Dynamic Obstacle Curriculum DAgger

本轮活跃入口[dynamic_protocol.md](dynamic_protocol.md)。先dynamic_run init/gate/freeze/train，后dynamic_evaluate evaluate/timing与结果报告；三臂×四架构×三种子是预算，只有实际完成日志才能标为结果。新结果results/flynav_v03_dynamic_dagger_20261030_02；旧代码/结果只读。

# Completed Recovery-Aware Replay A / 2026-10-30

A-02 is complete: [report](../../results/flynav_v03_recovery_A_20261030_02/report.md), [decisions](../../results/flynav_v03_recovery_A_20261030_02/interpretation.md). NO-GO for this sampler: Bio arrival difference −3.6 percentage points, collision +5.8; identical-start recovery also declined. B was not triggered. Read [frozen protocol](recovery_protocol.md), [config](recovery_config.json), [field map](../../results/flynav_v03_recovery_A_20261030_02/field_mapping.md). Standard and Recovery are freshly trained from the same BC state on the same final labelled pool, 2048 updates each; historical 28.9% is not the paired baseline. Bio/Small/Scrambled all receive both methods. Student inputs, architecture and physics stay fixed.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
py -3 -B -m research.flynav_v03.recovery_data --stage init --out results/flynav_v03_recovery_A_new
py -3 -B -m research.flynav_v03.recovery_data --stage index --out results/flynav_v03_recovery_A_new
py -3 -B -m research.flynav_v03.recovery_train --stage plans --out results/flynav_v03_recovery_A_new
py -3 -B -m research.flynav_v03.recovery_train --stage train --out results/flynav_v03_recovery_A_new
py -3 -B -m research.flynav_v03.recovery_evaluate --stage bank --out results/flynav_v03_recovery_A_new
py -3 -B -m research.flynav_v03.recovery_evaluate --stage evaluate --out results/flynav_v03_recovery_A_new
py -3 -B -m research.flynav_v03.recovery_evaluate --stage timing --out results/flynav_v03_recovery_A_new
py -3 -B -m research.flynav_v03.recovery_report --out results/flynav_v03_recovery_A_new
```

Use a new output directory. Recovery frame caps apply per full-pool exposure epoch (4), with at most 8 across this budget; normal startup draws retain the disclosed short diversity window. All draw plans/identities are saved. Snapshot capture restores visual/physical history before render and retains the remaining time budget; teacher recovery never filters the bank. Targeted checks are in `recovery_tests.py`. Current A-02 coverage does not meet the pre-unblinding trigger for B. No automatic new architecture, dopamine or deployment extension.

The earlier result statuses below are historical.

# Completed pooled DAgger / 2026-10-30

Four rounds, three seeds and the sealed 60-world closed-loop/OOD evaluation are complete. [Chinese report](../../results/flynav_v03_dagger_20261029_01/report.md), [research decisions](../../results/flynav_v03_dagger_20261029_01/interpretation.md). Bio success/collision=28.9%/50.0%; Small=35.0%/39.4%. Safe navigation and extra LC4 value remain unestablished. The active v0.3 task is actual DAgger training and closed-loop comparison. Read [frozen protocol](dagger_protocol.md), [config](dagger_config.json), [smoke report](../../results/flynav_v03_dagger_20261029_smoke/report.md). Four models share student-visited labels; BC-extra matches new labels and updates using expert-only trajectories. The dopamine branch is frozen. Historical scopes below do not override this task.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
py -3 -B -m research.flynav_v03.dagger_run --stage init --out results/flynav_v03_dagger_new
py -3 -B -m research.flynav_v03.dagger_run --stage train --out results/flynav_v03_dagger_new
py -3 -B -m research.flynav_v03.dagger_evaluate --out results/flynav_v03_dagger_new
py -3 -B -m research.flynav_v03.dagger_evaluate --out results/flynav_v03_dagger_new --timing
py -3 -B -m research.flynav_v03.dagger_report --out results/flynav_v03_dagger_new
```

The final test command requires training_complete.json, refuses an existing final directory, and uses only validation-selected checkpoints. Targeted checks: `py -3 -B -m unittest research.flynav_v03.dagger_tests -v`. Do not rerun completed historical experiments.

# Latest executed results / 2026-10-29

Formal experiments are complete for this round: [workspace report](../../../../FLYNAV_V03_EXPERIMENT_REPORT_20261029.md), [fresh-scene continuation](../../results/flynav_v03_control_balance_20261029_01/report.md), [original BC and local-plasticity controls](../../results/flynav_v03_dopamine_20261029_01/report.md).

The code has been trained and run, but reliable navigation and an extra MaleCNS advantage are not established. Next priority is DAgger/state coverage. The earlier smoke-only scope below is historical. Formal reproduction commands are in each result directory's execution.md and the protocol files.

# FlyNav v0.3

2026-10-29 latest scope: core implementation/design is delivered here; the user assigns formal execution to Sol High. Start with [execution handoff](sol_high_handoff.md), [dopamine research decision](dopamine_research_decision.md), and [training design](dopamine_training_design.md).

The non-gradient prototype is `dopamine.py` / `dopamine_run.py`. The latest [actual smoke report](../../results/flynav_v03_dopamine_20261029_smoke02/report.md) contains only three training episodes and two independent held-out scenes. Formal effectiveness, three-seed comparisons and OOD remain unexecuted. Gradient code below is retained as a baseline; [initial gradient smoke](../../results/flynav_v03_20261029_smoke/report.md) is a development record, not a scientific comparison.

```powershell
py -3 -B -m research.flynav_v03.dopamine_run --smoke --out results/flynav_v03_dopamine_new_smoke
```

The only active research mainline, authorized 2026-10-29. Historical v0.1/v0.2 sources and results remain read-only. This module trains a causal image-driven network and a policy in a synthetic two-dimensional differential-drive world; it does not establish real-robot safety or new biological synapses.

From the engineering repository root, use Python 3.12 with NumPy, SciPy, matplotlib and CPU PyTorch. The separate research environment is recorded in each result directory; production package requirements are unchanged.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
py -3 -B -m unittest research.flynav_v03.test_v03 -v
py -3 -B -m research.flynav_v03.experiment --stage init --out results/flynav_v03_20261029_01
py -3 -B -m research.flynav_v03.experiment --stage extract --out results/flynav_v03_20261029_01
py -3 -B -m research.flynav_v03.experiment --stage risk --out results/flynav_v03_20261029_01
py -3 -B -m research.flynav_v03.experiment --stage collect --out results/flynav_v03_20261029_01
py -3 -B -m research.flynav_v03.experiment --stage policy --out results/flynav_v03_20261029_01
```

Use a new output directory for reproduction; `init` refuses an existing directory. `--smoke` at initialization gives a distinct small engineering test. Stages are explicit so completed extraction need not repeat when a downstream stage changes.

See [architecture](architecture.md), [protocol](protocol.md), [implementation](implementation.md), [principles](principles.md), and [next steps](next_steps.md).

## 本批动态实验复现（新的输出目录）

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONIOENCODING='utf-8'
py -3 -B -m unittest research.flynav_v03.dynamic_tests -v
py -3 -B -m research.flynav_v03.dynamic_run --stage init --out results/flynav_v03_dynamic_dagger_new
py -3 -B -m research.flynav_v03.dynamic_run --stage gate --out results/flynav_v03_dynamic_dagger_new
py -3 -B -m research.flynav_v03.dynamic_pipeline --out results/flynav_v03_dynamic_dagger_new
```

pipeline顺序freeze→train→evaluate→timing→report，逐阶段logs/与pipeline_status.json。报告解释需根据实际结果撰写interpretation.md。OOD使用每类首个hard子集，原_02有封存前后修正留档；重新复现属于同一冻结基准，不得称全新确认性测试。阶段单独入口见dynamic_run/dynamic_evaluate的`--help`。完整当前结论在结果目录，代码存在不表示模型已训练。
