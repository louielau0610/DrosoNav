# CUDA Graphs & Triton Kernel Fusion Study for DrosoNav

This study profiles and optimizes GPU execution of DrosoNav's **912-parameter recurrent navigation policy** (`81`-scalar recurrent state across 6 tensors) under strict IEEE FP32 (`allow_tf32=False`, `cudnn_allow_tf32=False`) inside a reproducible Linux CUDA container (`PyTorch 2.6.0+cu124`, **Triton 3.2.0**, NVIDIA GeForce RTX 4060 Laptop GPU, 8 GiB VRAM).

All published simulation tables (`results/summary.json`, `results/blind300.csv`) and bundled checkpoints (`drosonav/checkpoints/*.pt`) remain completely untouched and verified (`1,362 / 1,500` safe passages, `90.8%`).

---

## 1. Root-Cause Profiling Audit

Profiling DrosoNav's recurrent circuit revealed an extreme **tiny-tensor launch-bound regime**:

1. **Single-step control inference (`B=1`, `912` deployed params)**: One call to `DrosoNav.policy()` dispatches **`3,984` eager `aten::` operators** over tensors as small as `(1, 64)` and `(1, 8, 13)`. Under TorchInductor with native Linux Triton, those **`3,984` eager ops fuse into `63` Triton kernels (`63.24×` dispatch compression)**.
2. **Recurrent PPO training (`drosonav/train.py`, `64 envs × 256 steps × 4 epochs`, `32`-step BPTT)**:
   - Uncaptured eager training (`--eager`) requires **`191.19 s/round`** (`637 min` for 200 rounds).
   - The existing `Window` CUDA Graph wrapper already achieves **`18.05×`** (`10.59 s/round`), but leaves four concrete overheads:
     1. Copying the invariant 21-tensor `World` struct (~7.6 MiB) 64 times/round (`rollout_window=4`) and cloning/concatenating 64 rollout chunks.
     2. Running `zero_grad`, `clip_grad_norm_`, and `Adam.step()` outside the CUDA Graph on all 64 minibatches/round, plus 64 per-minibatch H2D lane index transfers.
     3. Unfused ATen kernels during rollout collection.
     4. Synchronous CPU `pack_worlds()` (64 SciPy Dijkstra + Euclidean distance transforms per round) blocking the GPU between rounds.
   - **Critical CUDA Graph lifetime bug caught during parity auditing**: Capturing `s_init_mb` (the zeroed recurrent reset tensor) as a local variable inside `_ensure_captured()` without retaining a strong Python reference in `self._static` allowed PyTorch's caching allocator to recycle its GPU buffer during `g_collect`, causing `0.130` Round-1 parameter drift. Retaining `s_init_mb` in `self._static` restored **`2.38e-7` max abs parameter parity** (`mean = 2.32e-9`) after a full 64-minibatch PPO round (guarded by unit test `test_cuda_graph_static_dict_retains_initial_reset_tensor`).

---

## 2. Experiment P1 — Real-Time Control Inference Tail Latency (`B ∈ {1, 8, 64}`)

Measured on clean commit `3f790ccb` (`git_dirty=False`, `K=5` randomized blocks, `1,250` synchronized closed-loop ticks/mode for `V1`–`V4`, `100` ticks for `V0`, plus `200`-step pipelined CUDA Event bursts; verified `5/5` SHA-256 artifacts):

![Experiment P1 Inference Latency Ladder](../results/cuda_graphs_benchmark/figures/fig1_inference_latency_ladder.png)

| Batch | Engine | Closed-Loop P50 (µs) | Closed-Loop P99 (µs) | Closed-Loop P99.9 (µs) | Pipelined GPU (µs) | Speedup vs. Eager (Pipe / Closed) | Speedup vs. V1 Graph (Pipe) | 50-Step Max Cmd Diff |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | `V0_eager` | 37,699.0 | 70,543.6 | 83,468.5 | 32,569.1 | 1.0× / 1.0× | 0.04× | `0.00e+00` |
| **1** | `V1_hand_cuda_graph` (ATen) | 1,976.8 | 7,445.3 | 9,391.8 | 1,414.9 | 23.0× / 18.6× | 1.00× | `0.00e+00` |
| **1** | `V2_triton_default` | 2,415.8 | 5,035.7 | 6,872.2 | 2,557.7 | 12.7× / 15.5× | 0.55× | `6.71e-08` |
| **1** | `V3_triton_reduce_overhead` | 588.5 | 1,947.9 | 5,188.3 | 299.6 | 108.7× / 59.3× | 4.72× | `6.71e-08` |
| **1** | **`V4_triton_hand_cuda_graph`** | **375.5** | **842.6** | **1,099.5** | **122.3** | **266.4× / 101.9×** | **11.57×** | **`6.71e-08`** |
| **8** | `V0_eager` | 37,095.4 | 53,096.9 | 53,700.8 | 31,888.7 | 1.0× / 1.0× | 0.05× | `0.00e+00` |
| **8** | `V1_hand_cuda_graph` (ATen) | 1,980.2 | 4,652.7 | 10,744.9 | 1,494.8 | 21.3× / 17.0× | 1.00× | `0.00e+00` |
| **8** | **`V4_triton_hand_cuda_graph`** | **391.5** | **992.7** | **1,550.8** | **168.4** | **189.3× / 87.8×** | **8.88×** | **`6.71e-08`** |
| **64** | `V0_eager` | 36,754.5 | 49,434.9 | 55,193.2 | 32,455.7 | 1.0× / 1.0× | 0.05× | `0.00e+00` |
| **64** | `V1_hand_cuda_graph` (ATen) | 1,905.0 | 2,554.2 | 2,740.5 | 1,656.3 | 19.6× / 19.2× | 1.00× | `0.00e+00` |
| **64** | **`V4_triton_hand_cuda_graph`** | **370.7** | **1,030.7** | **2,193.4** | **197.1** | **164.7× / 82.1×** | **8.40×** | **`7.45e-08`** |

**Key takeaway**: Hand-engineered ATen CUDA Graphs (`V1`, `1,415 µs`) eliminate host launch latency, **not** GPU-side inter-kernel dispatch and memory round-trips across ~3,984 tiny ops. Conversely, Inductor's `reduce-overhead` (`V3`, `299.6 µs` pipelined / `588.5 µs` closed P50) fuses kernels but still incurs Python `CUDAGraphTree` bookkeeping per step. Capturing `torch.compile(mode="default")` directly inside a zero-overhead static `torch.cuda.CUDAGraph` (`V4`, [`StaticPolicyGraphRunner`](../drosonav/cuda_graph_engine.py)) combines both gains — delivering **sub-millisecond closed-loop P99 (`842.6 µs` at `B=1`, `83.7×` below Eager and `8.84×` below ATen CUDA Graphs)** and **`122.3 µs` pipelined hardware execution (`266.4×` vs. Eager, `11.57×` vs. ATen CUDA Graphs)** at FP32 epsilon parity (`6.71e-8` over 50 recurrent ticks).

---

## 3. Experiment P2 — Recurrent PPO Training Decomposition & Amdahl's Law

Measured over 5 curriculum rounds (`64 envs × 256 steps × 4 epochs`, `64` Adam updates/round, cosine LR annealing with 0-D GPU tensor learning rates, live `9.9 Hz` NVML telemetry):

![Experiment P2 PPO Training Decomposition](../results/cuda_graphs_benchmark/figures/fig2_ppo_training_breakdown.png)

| Variant | Steady Rounds | CPU `pack_worlds` (ms) | GPU `collect+gae` (ms) | GPU `optimize` (ms) | Total Round (ms) | Env-Steps/s | Speedup vs. T0 / T1 | Round-1 Max Param Diff vs. T0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `T0_eager` | 1 (`n=1`) | 173.7 | 12,858.7 | 178,156.5 | 191,188.9 | 85.7 | 1.00× / 0.06× | `0.0` (ref) |
| `T1_existing_window_graph` | 4 (`r=2..5`) | 138.8 | 637.7 | 9,814.9 | 10,591.4 ± 11.2 | 1,546.9 | 18.05× / 1.00× | `0.0` |
| `T2_hardened_cuda_graph` | 4 (`r=2..5`) | 134.6 | 627.2 | **8,987.5** | 9,749.4 ± 17.7 | 1,680.5 | 19.61× / 1.09× | **`2.38e-7`** |
| **`T3_hybrid_triton_rollout_hardened_graph`** | 4 (`r=2..5`) | **3.9** | **248.0** | **8,987.0** | **9,238.9 ± 38.1** | **1,773.4** | **20.69× / 1.15×** | **`9.13e-5`** |

![Experiment P2 Parity and Trajectories](../results/cuda_graphs_benchmark/figures/fig3_parity_and_trajectories.png)

### Honest Amdahl's Law & PyTorch 2.6 Limitation Analysis

1. **What improved dramatically**:
   - Async CPU `ParallelWorldPrefetcher` reduced visible `pack_worlds` stall by **`36×`** (`138.8 ms → 3.9 ms`).
   - Triton-fused `collect` CUDA Graph cut `collect+gae` by **`2.57×`** vs. `T1` (`637.7 ms → 248.0 ms`, **`51.8×`** vs. Eager).
   - Moving `zero_grad`, `clip_grad_norm_`, and `Adam(fused=True, capturable=True)` (with in-place 0-D tensor LR updates) inside `g_opt` cut `optimize` by **`827 ms/round`** (`9,815 ms → 8,987 ms`, `-8.4%`) with exact Round-1 parameter parity (`2.38e-7` max, `2.32e-9` mean).
2. **Why total round speedup vs. `T1` is bounded at `1.15×` (`20.69×` vs. Eager)**:
   - By Amdahl's Law, **`optimize` (64 minibatches of 32-step unfused ATen BPTT) now accounts for `97.3%` (`8.99 s / 9.24 s`)** of total round wall-clock time.
   - Attempting manual `torch.cuda.graph()` capture around Triton-compiled 32-step BPTT backward in PyTorch `2.6.0+cu124` triggers `CUDA error: operation would make the legacy stream depend on a capturing blocking stream` inside `Variable._execution_engine.run_backward`. Accordingly, `T3` pairs Triton+CUDAGraph for rollout collection with Hardened ATen CUDAGraph for BPTT optimization and documents this framework boundary honestly rather than claiming unsupported backward fusion.
3. **Multi-round chaotic RL divergence**: Round-1 (`3.65107` across all four variants) and Round-2 (`3.19519` `T1` vs. `3.19519` `T2` vs. `3.19517` `T3`) match closely; by Round 5, discrete obstacle-contact boundary crossings naturally amplify `1e-7` rounding into `0.26` max (`0.0038` mean) parameter separation along statistically equivalent learning curves.

---

## 4. Usage & Verification

```bash
# Train with hardened hoisted-World + in-graph Adam CUDA Graphs (+ optional Linux Triton rollout)
python -m drosonav.train --device cuda --fast-graphs --output runs/fast_training
python -m drosonav.train --device cuda --fast-graphs --triton-rollout --output runs/fast_triton_training

# Verify published CUDA benchmark artifacts (read-only SHA-256 check, no GPU required)
python -m drosonav.bench_cuda --verify results/cuda_graphs_benchmark

# Regenerate all 3 figures (SVG + 300 DPI PNG) from verified artifacts
python -m drosonav.plot_cuda_bench --input results/cuda_graphs_benchmark

# Run offline published trial audit + CUDA engine unit tests
python tools/verify_results.py
python -m unittest discover -s tests -p "test_results_audit.py" -v
python -m unittest discover -s tests -p "test_cuda_graph_engine.py" -v
```
