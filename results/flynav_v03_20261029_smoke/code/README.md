# FlyNav v0.3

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

See [architecture](architecture.md), [protocol](protocol.md), [implementation](implementation.md), [principles](principles.md), and [next steps](next_steps.md). Actual status and results will be linked here after execution.
