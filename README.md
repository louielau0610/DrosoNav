# DrosoNav

DrosoNav is a **912-parameter recurrent policy** for local navigation around moving obstacles. Trained in 2D, it guided a simulated Go2 quadruped through **1,362 of 1,500 blind trials (90.8%)** in 3D MuJoCo. A separate frozen gait controller drives the robot's 12 joints.

[Policy](drosonav/policy.py) · [PPO training](drosonav/train.py) · [MuJoCo evaluation](drosonav/evaluate.py) · [Trial data](results/blind300.csv) · [ONNX export](drosonav/runtime.py)

## What changed the outcome?

Obstacle motion mattered. The policy cleared every symmetric wall but passed only **121 of 180 continuous crossings**. That pattern accounts for 59 of the 138 failures in the blind evaluation.

![Safe passage by obstacle pattern, ranging from 67.2% for continuous crossings to 100% for symmetric walls and stalled obstacles.](results/blind300-patterns.svg)

A trial counts as a safe passage when the rear of the body clears the obstacle zone without a collision, boundary violation, excessive tilt or fall. The blind run ended in 127 collisions, nine timeouts and two boundary violations.

| Simulation suite | Layouts × mirror directions × training seeds | Safe passages | Rate |
| --- | ---: | ---: | ---: |
| `heldout100` | 50 × 2 × 5 | 461 / 500 | 92.2% |
| `confirmatory200` | 100 × 2 × 5 | 951 / 1,000 | 95.1% |
| `blind300` | 150 × 2 × 5 | 1,362 / 1,500 | 90.8% |

The [results summary](results/summary.json) reports a 95% confidence interval of **87.8–93.7%** for `blind300`, resampling base layouts to keep mirror pairs and seeds together. In a separate `heldout100` experiment, safe passage fell from 92.2% with no added command delay to 84.6% at 100 ms and 81.0% at 200 ms. These measurements describe simulation performance.

## Verify the saved trials

Run these commands from the repository root with Python 3.12. The [audit](tools/verify_results.py) uses only the standard library.

```bash
python tools/verify_results.py
python -m unittest discover -s tests -p test_results_audit.py -v
```

Look for `Safe passages: 1362/1500 (90.8%)` and `Mean minimum clearance: 165.15 mm`. The audit checks mirror coverage, outcomes and clearance against the saved summary. It leaves the physics simulation and confidence interval unchanged. The [scenario tests](tests/test_results.py) also compare identities with the generator.

## Run a simulation

Use a clean Python 3.12 environment. The package includes [five checkpoints](drosonav/checkpoints), the Go2 model, meshes and gait controller. See the [asset inventory](drosonav/platform/go2/sources.json) and [upstream licenses](drosonav/platform/go2/vendor).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[paper,paper-cpu]'
python -m drosonav.evaluate --suite pilot24 --seeds 101 --output runs/pilot24
```

The pilot uses one checkpoint, 24 scenarios and the default OpenVINO CPU backend. For the full blind suite or a delay experiment, choose separate output directories.

```bash
python -m drosonav.evaluate --suite blind300 --output runs/blind300
python -m drosonav.evaluate --suite heldout100 --delay-ms 100 --output runs/delay100
python -m drosonav.evaluate --suite heldout100 --delay-ms 200 --output runs/delay200
```

Each run writes a scenario manifest, per-trial records and `benchmark_summary.json`. To resume an interrupted run, repeat the same command with `--resume`.

## Run one policy step

At 10 Hz, the policy combines goal direction, estimated body motion and up to eight obstacle tracks. Five differentiable modules handle sensing, passage selection, goal comparison, steering and yielding. The recurrent state contains 81 scalars across six tensors.

This example uses a stationary robot, a goal straight ahead and no obstacles. For a sequence, feed the returned state into the next call. See the [observation encoding](drosonav/observations.py) for field definitions.

```python
import torch
from drosonav import load_policy

policy = load_policy(seed=101)
ego = torch.tensor([[1.6, 0., 0., 1., 0., 0., 0., 0., 0.08, 0.9, 0.9, 0.1, 0.9]])
tracks = torch.zeros(1, 8, 13)
state = policy.initial(batch=1)
with torch.inference_mode():
    command, state, _ = policy.step(ego, tracks, state)
print(command[0].tolist())  # Forward speed (m/s) and yaw rate (rad/s)
```

## Retrain or export

The default recurrent PPO schedule uses five stages of 40 rounds each, or 3,276,800 environment transitions per seed. The first two commands train on CUDA and evaluate the resulting weights. The final command independently exports the bundled seed-101 policy with its motor command and next recurrent state.

```bash
python -m drosonav.train --device cuda --output runs/training
python -m drosonav.train --device cuda --fast-graphs --output runs/training_fast
python -m drosonav.evaluate --suite blind300 --models runs/training/trained_models --output runs/retrained
python -m drosonav.runtime --checkpoint drosonav/checkpoints/flynav_core_v2_s101.pt --motor-only --output runs/drosonav.onnx
```

For the separate experimental GPU performance study (CUDA Graph & Linux Triton kernel-fusion inference latency and PPO stage decomposition with SHA-256 provenance, kept independent of the mainline `90.8%` navigation evaluation above), see [docs/cuda_graphs_optimization.md](docs/cuda_graphs_optimization.md).
