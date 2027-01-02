"""Rigorous CUDA Graph & Triton benchmark suite with NVML telemetry and SHA-256 provenance.

Runs two controlled GPU studies on DrosoNav without modifying any published paper artifacts:

1. **Experiment P1 — Real-Time Control Inference Tail Latency (B in {1, 8, 64})**:
   Compares V0 (Eager), V1 (Hand ATen CUDAGraph), V2 (Triton default),
   V3 (Triton reduce-overhead), and V4 (Hybrid Triton default + Static CUDAGraph)
   with per-step synchronized microsecond P50/P95/P99/P99.9 latency, pipelined GPU
   hardware replay latency, ATen-to-Triton kernel fusion count, 50-step recurrent
   trajectory parity, paired ratio-of-means 95% bootstrap CIs, and live 10 Hz NVML telemetry.

2. **Experiment P2 — Recurrent PPO Training Decomposition & Multi-Round Parity**:
   Compares T0 (Eager), T1 (Existing DrosoNav Window CUDA Graph), T2 (Hardened CUDA Graph:
   hoisted World + W=32 buffers + in-graph clip_grad_norm & capturable fused Adam), and
   T3 (Hybrid Triton-Fused Rollout + Hardened Graph + Overlapped CPU World Prefetch)
   with stage decomposition (pack_worlds, collect+gae, optimize), multi-round weight/loss
   parity, and live NVML telemetry.

Usage:
    python -m drosonav.bench_cuda --output results/cuda_graphs_benchmark
    python -m drosonav.bench_cuda --verify results/cuda_graphs_benchmark
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
import torch

from drosonav import DrosoNav, load_policy
from drosonav.cuda_graph_engine import (
    HardenedPPOGraphTrainer,
    ParallelWorldPrefetcher,
    PolicyStepModule,
    StaticPolicyGraphRunner,
    create_capturable_optimizer,
    get_optimizer_lr_float,
)
from drosonav.scenarios import curriculum_batch
from drosonav.surrogate import initial_plant, pack_worlds, sense
from drosonav.train import (
    TrainingSchedule,
    adjust_actor_rate,
    advantages,
    anneal,
    configure_windows,
    create_optimizer,
    rollout_noise,
)


PROVENANCE_FILENAME = "provenance_manifest.json"
PROVENANCE_SCHEMA_VERSION = "drosonav_cuda_bench_v1"


# ---------------------------------------------------------------------------
# Canonical LF I/O & SHA-256 Provenance
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_lf(path: Path, payload: Any) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n"
    path.write_bytes(text.encode("utf-8"))
    return {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def write_csv_lf(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def verify_provenance_manifest(output_dir: Path) -> tuple[bool, list[str], dict[str, Any]]:
    """Read-only SHA-256 & byte-size integrity verifier for cuda_graphs_benchmark outputs."""
    manifest_path = output_dir / PROVENANCE_FILENAME
    errors: list[str] = []
    if not manifest_path.is_file():
        return False, [f"Missing {PROVENANCE_FILENAME} in {output_dir}"], {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"Invalid JSON in {manifest_path}: {exc}"], {}

    if manifest.get("schema_version") != PROVENANCE_SCHEMA_VERSION:
        errors.append(
            f"Unsupported schema_version={manifest.get('schema_version')!r} "
            f"(expected {PROVENANCE_SCHEMA_VERSION!r})"
        )
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        errors.append("Manifest contains no registered artifacts")
        return False, errors, manifest

    seen_paths: set[str] = set()
    verified = 0
    for item in artifacts:
        rel = item.get("relative_path")
        expected_size = item.get("size_bytes")
        expected_sha = item.get("sha256")
        if not isinstance(rel, str) or not rel:
            errors.append(f"Invalid relative_path entry: {item!r}")
            continue
        if rel in seen_paths:
            errors.append(f"Duplicate artifact path: {rel}")
            continue
        seen_paths.add(rel)
        if not isinstance(expected_size, int) or expected_size < 0:
            errors.append(f"Invalid size_bytes for {rel}: {expected_size!r}")
            continue
        if not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
            errors.append(f"Invalid sha256 for {rel}: {expected_sha!r}")
            continue
        target = output_dir / rel
        if not target.is_file():
            errors.append(f"Missing artifact: {rel}")
            continue
        actual_size = target.stat().st_size
        actual_sha = sha256_file(target)
        if actual_size != expected_size:
            errors.append(f"Size mismatch for {rel}: expected {expected_size}, got {actual_size}")
            continue
        if actual_sha != expected_sha:
            errors.append(
                f"SHA-256 mismatch for {rel}: expected {expected_sha[:16]}..., got {actual_sha[:16]}..."
            )
            continue
        verified += 1

    return len(errors) == 0, errors, {
        "schema_version": manifest.get("schema_version"),
        "run_id": manifest.get("run_id"),
        "git_commit": manifest.get("git_commit"),
        "git_dirty": manifest.get("git_dirty"),
        "verified": verified,
        "total": len(artifacts),
    }


# ---------------------------------------------------------------------------
# Environment & Lightweight NVML Telemetry
# ---------------------------------------------------------------------------

def _git_info(repo_dir: Path) -> dict[str, Any]:
    in_container = Path("/.dockerenv").exists() or os.path.exists("/run/.containerenv")
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_dir), stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=str(repo_dir), stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(repo_dir), stderr=subprocess.DEVNULL, text=True
        ).strip()
        return {"git_commit": sha, "git_dirty": dirty, "git_branch": branch, "git_source": "git_repo"}
    except Exception:
        if in_container and os.environ.get("DROSONAV_GIT_COMMIT"):
            dirty_env = os.environ.get("DROSONAV_GIT_DIRTY", "").strip().lower()
            dirty_val: bool | None = True if dirty_env in {"1", "true", "yes"} else (False if dirty_env in {"0", "false", "no"} else None)
            return {
                "git_commit": os.environ["DROSONAV_GIT_COMMIT"].strip(),
                "git_dirty": dirty_val,
                "git_branch": os.environ.get("DROSONAV_GIT_BRANCH", "").strip() or None,
                "git_source": "env_injected_container",
            }
        return {"git_commit": None, "git_dirty": None, "git_branch": None, "git_source": "unavailable"}


def collect_environment(device: torch.device, repo_dir: Path) -> dict[str, Any]:
    triton_ver = None
    try:
        import triton

        triton_ver = getattr(triton, "__version__", None)
    except Exception:
        triton_ver = None
    gpu_info: dict[str, Any] = {}
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        gpu_info = {
            "name": props.name,
            "total_memory_mib": round(props.total_memory / (1024**2), 2),
            "compute_capability": f"{props.major}.{props.minor}",
            "multi_processor_count": int(props.multi_processor_count),
        }
    return {
        "utc_timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "os_platform": platform.platform(),
        "in_container": Path("/.dockerenv").exists(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "triton_version": triton_ver,
        "tf32_matmul_allowed": bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else False,
        "tf32_cudnn_allowed": bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else False,
        "device": str(device),
        "gpu": gpu_info,
        **_git_info(repo_dir),
    }


class NVMLSampler:
    """Lightweight read-only 10 Hz background NVML telemetry collector (no fake zeros)."""

    def __init__(self, device_index: int = 0, interval_s: float = 0.1) -> None:
        self.device_index = device_index
        self.interval_s = interval_s
        self.samples: list[dict[str, Any]] = []
        self.available = False
        self.unsupported_fields: dict[str, str] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml: Any = None
        self._handle: Any = None
        self.gpu_uuid: str | None = None

    def start(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            uuid = pynvml.nvmlDeviceGetUUID(self._handle)
            self.gpu_uuid = uuid.decode("utf-8") if isinstance(uuid, bytes) else str(uuid)
            self.available = True
        except Exception as exc:
            self.available = False
            self.unsupported_fields["nvml_init"] = f"{type(exc).__name__}: {exc}"
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _safe_query(self, field: str, fn: Any) -> Any:
        try:
            return fn()
        except Exception as exc:
            self.unsupported_fields.setdefault(field, f"{type(exc).__name__}: {exc}")
            return None

    def _loop(self) -> None:
        nv = self._nvml
        h = self._handle
        while not self._stop.is_set():
            t0 = time.perf_counter()
            util = self._safe_query("utilization", lambda: nv.nvmlDeviceGetUtilizationRates(h))
            mem = self._safe_query("memory", lambda: nv.nvmlDeviceGetMemoryInfo(h))
            sample = {
                "monotonic_ts": t0,
                "sm_clock_mhz": self._safe_query("sm_clock_mhz", lambda: float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM))),
                "mem_clock_mhz": self._safe_query("mem_clock_mhz", lambda: float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM))),
                "temperature_c": self._safe_query("temperature_c", lambda: float(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))),
                "power_draw_w": self._safe_query("power_draw_w", lambda: float(nv.nvmlDeviceGetPowerUsage(h)) / 1000.0),
                "power_limit_w": self._safe_query("power_limit_w", lambda: float(nv.nvmlDeviceGetPowerManagementLimit(h)) / 1000.0),
                "enforced_power_limit_w": self._safe_query("enforced_power_limit_w", lambda: float(nv.nvmlDeviceGetEnforcedPowerLimit(h)) / 1000.0),
                "gpu_util_pct": float(util.gpu) if util is not None else None,
                "vram_used_mib": float(mem.used) / (1024**2) if mem is not None else None,
            }
            self.samples.append(sample)
            elapsed = time.perf_counter() - t0
            self._stop.wait(max(0.005, self.interval_s - elapsed))

    def window_summary(self, t_start: float, t_end: float) -> dict[str, Any]:
        win = [s for s in self.samples if t_start <= s["monotonic_ts"] <= t_end]
        if not win:
            return {"num_samples": 0}
        def _stat(key: str) -> dict[str, float | None]:
            vals = [s[key] for s in win if s.get(key) is not None]
            if not vals:
                return {"mean": None, "min": None, "max": None}
            return {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}

        return {
            "num_samples": len(win),
            "sm_clock_mhz": _stat("sm_clock_mhz"),
            "temperature_c": _stat("temperature_c"),
            "power_draw_w": _stat("power_draw_w"),
            "gpu_util_pct": _stat("gpu_util_pct"),
            "vram_used_mib": _stat("vram_used_mib"),
        }

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        dur = (
            (self.samples[-1]["monotonic_ts"] - self.samples[0]["monotonic_ts"])
            if len(self.samples) >= 2
            else 0.0
        )
        return {
            "available": self.available,
            "gpu_uuid": self.gpu_uuid,
            "num_samples": len(self.samples),
            "duration_s": round(dur, 3),
            "effective_hz": round(len(self.samples) / dur, 2) if dur > 0 else 0.0,
            "unsupported_fields": self.unsupported_fields,
        }


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------

def summarize_latencies_us(arr_us: list[float] | np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr_us, dtype=np.float64)
    mean = float(np.mean(a))
    std = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
    out: dict[str, Any] = {
        "n": int(len(a)),
        "mean_us": mean,
        "median_us": float(np.median(a)),
        "std_us": std,
        "cv_pct": (std / mean * 100.0) if mean > 0 else 0.0,
        "p95_us": float(np.quantile(a, 0.95)),
        "p99_us": float(np.quantile(a, 0.99)),
        "p99_9_us": float(np.quantile(a, 0.999)),
        "min_us": float(np.min(a)),
        "max_us": float(np.max(a)),
        "control_hz_from_mean": (1e6 / mean) if mean > 0 else 0.0,
    }
    if len(a) < 1000:
        out["p99_9_warning"] = f"n={len(a)} < 1000; P99.9 estimate is discrete/upper-bounded by sample max."
    return out


def paired_ratio_of_means_ci(
    ref_vals: list[float], cand_vals: list[float], *, n_boot: int = 2000, seed: int = 42
) -> dict[str, float]:
    """Paired bootstrap 95% CI for ratio-of-means speedup = mean(ref) / mean(cand)."""
    r = np.asarray(ref_vals, dtype=np.float64)
    c = np.asarray(cand_vals, dtype=np.float64)
    pt = float(np.mean(r) / np.mean(c))
    if len(r) < 2 or len(r) != len(c):
        return {"point_estimate": pt, "ci95_low": pt, "ci95_high": pt}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(r), size=(n_boot, len(r)))
    ratios = np.mean(r[idx], axis=1) / np.mean(c[idx], axis=1)
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    return {"point_estimate": pt, "ci95_low": float(lo), "ci95_high": float(hi)}


def summarize_p2_capture_time(variant_name: str, variant_data: dict[str, Any]) -> dict[str, Any]:
    """Classify a P2 variant's CUDA Graph capture timing without coercing missing/legacy values to measured."""
    raw_val = variant_data.get("capture_time_s")
    status = variant_data.get("capture_time_status")
    measured_flag = variant_data.get("capture_time_measured_separately")
    rounds = variant_data.get("rounds") or []
    r1_total_ms = variant_data.get("round1_total_ms_with_first_capture")
    if r1_total_ms is None and rounds and isinstance(rounds[0], dict):
        r1_total_ms = rounds[0].get("total_ms")
    r1_is_capture = bool(rounds and isinstance(rounds[0], dict) and rounds[0].get("is_warmup_or_capture"))

    if variant_name == "T0_eager" or status == "not_applicable_eager":
        return {
            "status": "not_applicable_eager",
            "is_measured": False,
            "measured_capture_time_s": None,
            "legacy_estimated_capture_time_s": None,
            "round1_total_ms_with_first_capture": None,
            "display": "N/A (eager)",
        }

    # Missing or explicitly unmeasured capture time must NEVER be coerced to 0 / 0.0
    if raw_val is None or raw_val == "" or status == "not_measured_separately":
        r1_note = f"; Round 1 total {float(r1_total_ms):.2f} ms" if r1_total_ms is not None else ""
        return {
            "status": "not_measured_separately",
            "is_measured": False,
            "measured_capture_time_s": None,
            "legacy_estimated_capture_time_s": None,
            "round1_total_ms_with_first_capture": float(r1_total_ms) if r1_total_ms is not None else None,
            "display": f"not measured separately (included in Round 1{r1_note})",
        }

    # Detect legacy historical T1 archive where capture_time_s was derived via hardcoded subtraction
    is_legacy_t1_estimate = (
        status == "legacy_estimate_not_measured_separately"
        or (
            variant_name == "T1_existing_window_graph"
            and status is None
            and measured_flag is not True
            and r1_is_capture
        )
    )
    if is_legacy_t1_estimate:
        est_s = float(raw_val)
        r1_note = f"; Round 1 total {float(r1_total_ms):.2f} ms" if r1_total_ms is not None else ""
        return {
            "status": "legacy_estimate_not_measured_separately",
            "is_measured": False,
            "measured_capture_time_s": None,
            "legacy_estimated_capture_time_s": est_s,
            "round1_total_ms_with_first_capture": float(r1_total_ms) if r1_total_ms is not None else None,
            "display": f"{est_s:.3f} s (legacy estimate, not measured separately{r1_note})",
        }

    meas_s = float(raw_val)
    eff_status = str(status) if status else "measured_precapture"
    return {
        "status": eff_status,
        "is_measured": True,
        "measured_capture_time_s": meas_s,
        "legacy_estimated_capture_time_s": None,
        "round1_total_ms_with_first_capture": float(r1_total_ms) if r1_total_ms is not None else None,
        "display": f"{meas_s:.3f} s (measured: {eff_status})",
    }


def render_p2_summary_markdown(p2: dict[str, Any]) -> str:
    """Render a provenance-safe Markdown summary table for Experiment P2 training decomposition."""
    variants = p2.get("variants", {})
    lines = [
        "| Variant | Timed Rounds Scope | Capture Time | Total Round Mean (ms) | Ratio vs. T0 Round 1 (n=1) | Steady Speedup vs. T1 (r=2..5) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for vname, vdata in variants.items():
        ss = vdata.get("steady_state_summary", {})
        cap = summarize_p2_capture_time(vname, vdata)
        n_rounds = ss.get("n_rounds", 0)
        scope = "Round 1 only (n=1)" if vname == "T0_eager" else f"Steady rounds r=2..{n_rounds + 1} (n={n_rounds})"
        tot_ms = ss.get("total_ms_mean")
        tot_s = f"{float(tot_ms):.2f}" if tot_ms is not None else "N/A"
        r_t0 = vdata.get("speedup_vs_t0_eager")
        r_t0_s = f"{float(r_t0):.2f}x" if r_t0 is not None else "N/A"
        sp_t1 = (vdata.get("speedup_vs_t1_existing_graph") or {}).get("point_estimate")
        sp_t1_s = "N/A (n=1 vs r=2..5)" if vname == "T0_eager" else (f"{float(sp_t1):.2f}x" if sp_t1 is not None else "N/A")
        lines.append(f"| `{vname}` | {scope} | {cap['display']} | {tot_s} | {r_t0_s} | {sp_t1_s} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Experiment P1 — Single-Step & Low-Batch Inference Tail Latency
# ---------------------------------------------------------------------------

def _make_realistic_inputs(batch_size: int, device: torch.device, seed: int = 101) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    ego = torch.zeros((batch_size, 13), dtype=torch.float32)
    ego[:, 0] = 1.6 + 0.1 * torch.randn(batch_size, generator=g)
    ego[:, 3] = 1.0
    ego[:, 4] = 0.5
    ego[:, 8] = 0.08
    ego[:, 9] = 0.9
    ego[:, 10] = 0.9
    ego[:, 11] = 0.1
    ego[:, 12] = 0.9
    objects = torch.zeros((batch_size, 8, 13), dtype=torch.float32)
    for slot in range(3):
        objects[:, slot, 0] = (0.4 + 0.35 * slot) / 4.0
        objects[:, slot, 1] = (-0.8 + 0.7 * slot) / 4.0
        objects[:, slot, 2] = 0.05 / 1.2
        objects[:, slot, 3] = (0.45 * (-1) ** slot) / 1.2
        objects[:, slot, 4] = 0.35
        objects[:, slot, 5] = 0.02
        objects[:, slot, 6] = 0.03
        objects[:, slot, 7] = 1.0
        objects[:, slot, 8] = 0.25
        objects[:, slot, 9] = 0.25
        objects[:, slot, 11] = 1.0
        objects[:, slot, 12] = float(slot + 1)
    noise = torch.randn((batch_size, 1), generator=g) * 0.2
    return ego.to(device), objects.to(device), noise.to(device)


def measure_kernel_fusion_compression(model: DrosoNav, device: torch.device) -> dict[str, Any]:
    """Measure exact Eager aten:: op count vs. Inductor fused Triton kernel count at B=1."""
    ego, objects, noise = _make_realistic_inputs(1, device)
    state = model.initial(1, device)
    smod = PolicyStepModule(copy.deepcopy(model).eval().to(device)).eval()
    with torch.no_grad():
        for _ in range(3):
            _ = smod(ego, objects, *state, noise)
        torch.cuda.synchronize(device)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            _ = smod(ego, objects, *state, noise)
            torch.cuda.synchronize(device)
    aten_calls = int(sum(r.count for r in prof.key_averages() if r.key.startswith("aten::")))
    unique_aten_ops = int(sum(1 for r in prof.key_averages() if r.key.startswith("aten::")))

    triton_kernels: int | None = None
    triton_error: str | None = None
    try:
        from torch._inductor.utils import run_and_get_code

        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        cmod = torch.compile(copy.deepcopy(smod), backend="inductor", mode="default")
        with torch.no_grad():
            _, codes = run_and_get_code(lambda: cmod(ego, objects, *state, noise))
        triton_kernels = int(sum(len(re.findall(r"async_compile\.triton\(", c)) for c in codes))
    except Exception as exc:
        triton_error = f"{type(exc).__name__}: {exc}"

    return {
        "batch_size": 1,
        "eager_aten_dispatch_calls": aten_calls,
        "eager_unique_aten_ops": unique_aten_ops,
        "inductor_fused_triton_kernels": triton_kernels,
        "fusion_compression_ratio": (
            round(aten_calls / triton_kernels, 2)
            if triton_kernels and triton_kernels > 0
            else None
        ),
        "triton_error": triton_error,
    }


def run_experiment_p1_inference(
    device: torch.device,
    *,
    batch_sizes: list[int],
    num_blocks: int = 5,
    steps_per_block_fast: int = 250,
    steps_per_block_eager: int = 20,
    pipelined_burst: int = 200,
    seed: int = 101,
) -> dict[str, Any]:
    """Experiment P1: 5-engine real-time control inference latency & recurrent trajectory parity."""
    print("=== Experiment P1: Single-Step & Low-Batch Control Inference ===", flush=True)
    base_model = load_policy(seed=seed).eval().to(device)
    budget = base_model.budget()
    fusion_stats = measure_kernel_fusion_compression(base_model, device)
    print(
        f"  Kernel fusion (B=1): {fusion_stats['eager_aten_dispatch_calls']} eager aten:: calls -> "
        f"{fusion_stats['inductor_fused_triton_kernels']} fused Triton kernels "
        f"({fusion_stats['fusion_compression_ratio']}x)",
        flush=True,
    )

    blocks_out: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    for bs in batch_sizes:
        print(f"  [P1] Batch size B={bs}...", flush=True)
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

        ego, objects, noise = _make_realistic_inputs(bs, device, seed=seed + bs)
        init_state = base_model.initial(bs, device)

        # Build deterministic 50-step Eager reference trajectory for recurrent parity
        ref_mod = PolicyStepModule(copy.deepcopy(base_model).eval().to(device)).eval()
        ref_traj: list[tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = []
        with torch.inference_mode():
            st_ref = tuple(x.clone() for x in init_state)
            for t in range(50):
                n_t = noise * (0.5 + 0.02 * t)
                out_t = ref_mod(ego, objects, *st_ref, n_t)
                cmd_t, st_ref = out_t[0].clone(), tuple(x.clone() for x in out_t[1:])
                ref_traj.append((cmd_t, st_ref))

        sampler = NVMLSampler()
        sampler.start()
        mode_objs: dict[str, dict[str, Any]] = {}

        # V0: Eager PyTorch
        def _run_v0(e, o, st, n, _m=ref_mod):
            out = _m(e, o, *st, n)
            return out[0], tuple(out[1:])

        mode_objs["V0_eager"] = {
            "step_fn": _run_v0,
            "pipelined_fn": lambda _m=ref_mod: _m(ego, objects, *init_state, noise),
            "compile_s": 0.0,
            "capture_s": 0.0,
            "is_eager": True,
        }

        # V1: Hand Static CUDAGraph (unfused ATen)
        r_v1 = StaticPolicyGraphRunner(copy.deepcopy(base_model), batch_size=bs, device=device, mode="cuda_graph")
        mode_objs["V1_hand_cuda_graph"] = {
            "step_fn": lambda e, o, st, n, _r=r_v1: _r.step(e, o, st, n, copy_outputs=False),
            "pipelined_fn": r_v1.replay_in_place,
            "compile_s": r_v1.compile_time_s,
            "capture_s": r_v1.capture_time_s,
            "is_eager": False,
        }

        # V2: Linux Triton torch.compile(mode="default")
        try:
            t_c0 = time.perf_counter()
            m_v2 = torch.compile(
                PolicyStepModule(copy.deepcopy(base_model).eval().to(device)).eval(),
                backend="inductor",
                mode="default",
            )
            with torch.inference_mode():
                for _ in range(3):
                    _ = m_v2(ego, objects, *init_state, noise)
            torch.cuda.synchronize(device)
            v2_comp_s = time.perf_counter() - t_c0

            def _run_v2(e, o, st, n, _m=m_v2):
                out = _m(e, o, *st, n)
                return out[0], tuple(out[1:])

            mode_objs["V2_triton_default"] = {
                "step_fn": _run_v2,
                "pipelined_fn": lambda _m=m_v2: _m(ego, objects, *init_state, noise),
                "compile_s": v2_comp_s,
                "capture_s": 0.0,
                "is_eager": False,
            }
        except Exception as exc:
            print(f"    V2_triton_default unavailable: {exc}", flush=True)

        # V3: Linux Triton torch.compile(mode="reduce-overhead")
        try:
            t_c0 = time.perf_counter()
            m_v3 = torch.compile(
                PolicyStepModule(copy.deepcopy(base_model).eval().to(device)).eval(),
                backend="inductor",
                mode="reduce-overhead",
            )
            with torch.inference_mode():
                for _ in range(4):
                    torch.compiler.cudagraph_mark_step_begin()
                    _ = m_v3(ego, objects, *init_state, noise)
            torch.cuda.synchronize(device)
            v3_comp_s = time.perf_counter() - t_c0

            def _run_v3(e, o, st, n, _m=m_v3):
                torch.compiler.cudagraph_mark_step_begin()
                out = _m(e, o, *st, n)
                return out[0].clone(), tuple(x.clone() for x in out[1:])

            def _pipe_v3(_m=m_v3):
                torch.compiler.cudagraph_mark_step_begin()
                return _m(ego, objects, *init_state, noise)

            mode_objs["V3_triton_reduce_overhead"] = {
                "step_fn": _run_v3,
                "pipelined_fn": _pipe_v3,
                "compile_s": v3_comp_s,
                "capture_s": 0.0,
                "is_eager": False,
            }
        except Exception as exc:
            print(f"    V3_triton_reduce_overhead unavailable: {exc}", flush=True)

        # V4: Hybrid Linux Triton default + Zero-Overhead Hand Static CUDAGraph
        try:
            r_v4 = StaticPolicyGraphRunner(
                copy.deepcopy(base_model), batch_size=bs, device=device, mode="triton_cuda_graph"
            )
            mode_objs["V4_triton_hand_cuda_graph"] = {
                "step_fn": lambda e, o, st, n, _r=r_v4: _r.step(e, o, st, n, copy_outputs=False),
                "pipelined_fn": r_v4.replay_in_place,
                "compile_s": r_v4.compile_time_s,
                "capture_s": r_v4.capture_time_s,
                "is_eager": False,
            }
        except Exception as exc:
            print(f"    V4_triton_hand_cuda_graph unavailable: {exc}", flush=True)

        # 50-step recurrent trajectory parity check for every active mode
        parity_by_mode: dict[str, dict[str, float]] = {}
        with torch.inference_mode():
            for mname, info in mode_objs.items():
                st_cur = tuple(x.clone() for x in init_state)
                max_cmd = 0.0
                max_state = 0.0
                for t in range(50):
                    n_t = noise * (0.5 + 0.02 * t)
                    cmd_t, st_nxt = info["step_fn"](ego, objects, st_cur, n_t)
                    st_cur = tuple(x.clone() for x in st_nxt)
                    ref_cmd, ref_st = ref_traj[t]
                    max_cmd = max(max_cmd, float((cmd_t - ref_cmd).abs().max().item()))
                    for a, b in zip(st_cur, ref_st, strict=True):
                        max_state = max(max_state, float((a - b).abs().max().item()))
                parity_by_mode[mname] = {
                    "steps_verified": 50,
                    "max_abs_command_diff": max_cmd,
                    "max_abs_state_diff": max_state,
                }

        # Balanced randomized blocks across active modes
        active_modes = list(mode_objs.keys())
        per_step_all: dict[str, list[float]] = {m: [] for m in active_modes}
        block_means_closed: dict[str, list[float]] = {m: [] for m in active_modes}
        block_means_pipelined: dict[str, list[float]] = {m: [] for m in active_modes}
        telem_windows: dict[str, list[dict[str, Any]]] = {m: [] for m in active_modes}

        with torch.inference_mode():
            for blk_idx in range(num_blocks):
                order = list(rng.permutation(active_modes))
                for mname in order:
                    info = mode_objs[mname]
                    n_steps = steps_per_block_eager if info["is_eager"] else steps_per_block_fast
                    st_cur = tuple(x.clone() for x in init_state)
                    # Warmup 5 ticks
                    for _ in range(5):
                        _, st_nxt = info["step_fn"](ego, objects, st_cur, noise)
                        st_cur = tuple(x.clone() for x in st_nxt)
                    torch.cuda.synchronize(device)

                    # 1. Closed-loop per-step synchronized latency (real control tick!)
                    tw0 = time.perf_counter()
                    step_us: list[float] = []
                    for _ in range(n_steps):
                        t0 = time.perf_counter()
                        _, st_nxt = info["step_fn"](ego, objects, st_cur, noise)
                        torch.cuda.synchronize(device)
                        t1 = time.perf_counter()
                        step_us.append((t1 - t0) * 1e6)
                        st_cur = tuple(x.clone() for x in st_nxt)

                    # 2. Pipelined hardware replay burst (single CUDA Event bracket)
                    n_burst = 10 if info["is_eager"] else pipelined_burst
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize(device)
                    ev0.record()
                    for _ in range(n_burst):
                        info["pipelined_fn"]()
                    ev1.record()
                    torch.cuda.synchronize(device)
                    pipe_us = float(ev0.elapsed_time(ev1)) * 1000.0 / n_burst
                    tw1 = time.perf_counter()

                    per_step_all[mname].extend(step_us)
                    block_means_closed[mname].append(float(np.mean(step_us)))
                    block_means_pipelined[mname].append(pipe_us)
                    telem_windows[mname].append(sampler.window_summary(tw0, tw1))

        telem_summary = sampler.stop()
        mode_summaries: dict[str, Any] = {}
        ref_closed = block_means_closed["V0_eager"]
        ref_pipe = block_means_pipelined["V0_eager"]
        v1_pipe = block_means_pipelined["V1_hand_cuda_graph"]

        for mname in active_modes:
            closed_stats = summarize_latencies_us(per_step_all[mname])
            pipe_stats = summarize_latencies_us(block_means_pipelined[mname])
            sp_closed = paired_ratio_of_means_ci(ref_closed, block_means_closed[mname], seed=seed + bs)
            sp_pipe = paired_ratio_of_means_ci(ref_pipe, block_means_pipelined[mname], seed=seed + bs + 1)
            sp_vs_v1 = paired_ratio_of_means_ci(v1_pipe, block_means_pipelined[mname], seed=seed + bs + 2)
            clks = [w["sm_clock_mhz"]["mean"] for w in telem_windows[mname] if w.get("sm_clock_mhz", {}).get("mean") is not None]
            temps = [w["temperature_c"]["max"] for w in telem_windows[mname] if w.get("temperature_c", {}).get("max") is not None]
            mode_summaries[mname] = {
                "compile_time_s": round(float(mode_objs[mname]["compile_s"]), 4),
                "capture_time_s": round(float(mode_objs[mname]["capture_s"]), 4),
                "closed_loop_per_step": closed_stats,
                "pipelined_cuda_event": {
                    "mean_us": pipe_stats["mean_us"],
                    "std_us": pipe_stats["std_us"],
                    "cv_pct": pipe_stats["cv_pct"],
                    "steps_per_sec_batch": (1e6 / pipe_stats["mean_us"]) * bs if pipe_stats["mean_us"] > 0 else 0.0,
                },
                "speedup_closed_vs_eager": sp_closed,
                "speedup_pipelined_vs_eager": sp_pipe,
                "speedup_pipelined_vs_aten_graph": sp_vs_v1,
                "parity_50step": parity_by_mode[mname],
                "telemetry": {
                    "sm_clock_mhz_mean": float(np.mean(clks)) if clks else None,
                    "temperature_c_max": float(np.max(temps)) if temps else None,
                },
            }
            print(
                f"    {mname:28s}: closed_P50={closed_stats['median_us']:8.1f}us "
                f"P99={closed_stats['p99_us']:8.1f}us | pipe={pipe_stats['mean_us']:7.1f}us "
                f"({sp_pipe['point_estimate']:6.1f}x vs Eager, {sp_vs_v1['point_estimate']:4.2f}x vs V1) "
                f"diff={parity_by_mode[mname]['max_abs_command_diff']:.2e}",
                flush=True,
            )
            csv_rows.append(
                {
                    "batch_size": bs,
                    "mode": mname,
                    "compile_time_s": mode_summaries[mname]["compile_time_s"],
                    "capture_time_s": mode_summaries[mname]["capture_time_s"],
                    "closed_n_steps": closed_stats["n"],
                    "closed_mean_us": round(closed_stats["mean_us"], 3),
                    "closed_p50_us": round(closed_stats["median_us"], 3),
                    "closed_p95_us": round(closed_stats["p95_us"], 3),
                    "closed_p99_us": round(closed_stats["p99_us"], 3),
                    "closed_p99_9_us": round(closed_stats["p99_9_us"], 3),
                    "closed_cv_pct": round(closed_stats["cv_pct"], 2),
                    "pipelined_mean_us": round(pipe_stats["mean_us"], 3),
                    "pipelined_std_us": round(pipe_stats["std_us"], 3),
                    "speedup_closed_vs_eager": round(sp_closed["point_estimate"], 3),
                    "speedup_closed_ci95_low": round(sp_closed["ci95_low"], 3),
                    "speedup_closed_ci95_high": round(sp_closed["ci95_high"], 3),
                    "speedup_pipe_vs_eager": round(sp_pipe["point_estimate"], 3),
                    "speedup_pipe_vs_aten_graph": round(sp_vs_v1["point_estimate"], 3),
                    "max_abs_command_diff_50step": parity_by_mode[mname]["max_abs_command_diff"],
                    "max_abs_state_diff_50step": parity_by_mode[mname]["max_abs_state_diff"],
                }
            )

        blocks_out.append(
            {
                "batch_size": bs,
                "active_modes": active_modes,
                "mode_summaries": mode_summaries,
                "telemetry_summary": telem_summary,
            }
        )
        del mode_objs
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "experiment": "drosonav_p1_inference_tail_latency",
        "policy_budget": budget,
        "kernel_fusion_b1": fusion_stats,
        "blocks": blocks_out,
        "csv_rows": csv_rows,
    }


# ---------------------------------------------------------------------------
# Experiment P2 — PPO Training Decomposition & 5-Round Parity
# ---------------------------------------------------------------------------

def _run_original_train_round_timed(
    model: DrosoNav,
    world: Any,
    sensor: torch.Tensor,
    explore: torch.Tensor,
    cfg: TrainingSchedule,
    runners: tuple[Any, Any, Any],
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, float]]:
    collect, optimize, _ = runners
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    plant = initial_plant(world)
    initial = state = model.initial(len(world.start), device)
    data, starts = [], []
    width = cfg.window
    for i in range(0, len(sensor), cfg.rollout_window):
        if i % width == 0:
            starts.append(tuple(t.detach().clone() for t in state))
        sl = slice(i, i + cfg.rollout_window)
        plant, state, arrays = collect(world, plant, state, sensor[sl], explore[sl], initial)
        data.append(tuple(t.detach().clone() for t in arrays))
    ego, objects, action, value, old_logp, reward, done, safe, contact = map(torch.cat, zip(*data))
    with torch.no_grad():
        boot_ego, boot_objects, _, _ = sense(world, plant, sensor[-1])
        _, bootstrap, _, _ = model.policy(boot_ego, boot_objects, state, body_extent=world.extent)
        adv, target = advantages(reward, value, done, bootstrap)
    torch.cuda.synchronize(device)
    tc = time.perf_counter()

    losses = []
    for _ in range(cfg.epochs):
        groups = rng.permutation(len(world.start)).reshape(-1, cfg.minibatch_lanes)
        for index in rng.permutation(len(starts) * len(groups)):
            k, group = divmod(index, len(groups))
            lanes = torch.as_tensor(groups[group], device=device)
            sl = slice(k * width, (k + 1) * width)
            replay = [a[sl][:, lanes] for a in (explore, ego, objects, action, old_logp, done, adv, target)]
            diag, loss = optimize(
                tuple(x[lanes] for x in initial), tuple(x[lanes] for x in starts[k]), world.extent[lanes], *replay
            )
            losses.append(torch.cat((loss.reshape(1), diag, optimize.grad_norm.reshape(1))).clone())
    values = torch.stack(losses).mean(0).tolist()
    torch.cuda.synchronize(device)
    to = time.perf_counter()

    diag_dict = dict(zip(("loss", "approx_kl", "clip_fraction", "value_loss", "preclip_grad_norm"), values))
    out = dict(
        diag_dict,
        rollout_completions=int(safe.sum()),
        rollout_contacts=int(contact.sum()),
        rollout_terminals=int(done.sum()),
    )
    timings = {
        "collect_gae_ms": (tc - t0) * 1e3,
        "optimize_ms": (to - tc) * 1e3,
        "gpu_total_ms": (to - t0) * 1e3,
    }
    return out, timings


def _param_diff_summary(state_a: dict[str, torch.Tensor], state_b: dict[str, torch.Tensor]) -> dict[str, float]:
    diffs = []
    for k in state_a:
        if state_a[k].is_floating_point():
            diffs.append((state_a[k].float() - state_b[k].float()).abs().reshape(-1))
    cat = torch.cat(diffs)
    return {
        "max_abs_param_diff": float(cat.max().item()),
        "mean_abs_param_diff": float(cat.mean().item()),
    }


def run_experiment_p2_training(
    device: torch.device,
    *,
    num_rounds: int = 5,
    include_eager_round: bool = True,
    seed: int = 101,
) -> dict[str, Any]:
    """Experiment P2: Full PPO training decomposition & multi-round numerical parity."""
    print("=== Experiment P2: Recurrent PPO Training Round Decomposition & Parity ===", flush=True)
    cfg = TrainingSchedule()
    env_steps_per_round = cfg.batch * cfg.steps
    variants_out: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    saved_round1_weights: dict[str, dict[str, torch.Tensor]] = {}
    saved_final_weights: dict[str, dict[str, torch.Tensor]] = {}

    sampler = NVMLSampler()
    sampler.start()

    # T0: Eager PyTorch (1 timed round due to ~240s/round cost; explicitly documented n=1)
    if include_eager_round:
        print("  [P2] Running T0_eager (1 full round, exact Round-1 reference)...", flush=True)
        torch.manual_seed(seed)
        m0 = DrosoNav().to(device)
        opt0 = create_optimizer(m0, cfg, device)
        runners0 = configure_windows(m0, opt0, capture=False)
        tw0 = time.perf_counter()
        t_p0 = time.perf_counter()
        specs, rng = curriculum_batch(seed, 0, 1, cfg.batch)
        world = pack_worlds(
            specs, rng, cfg.steps, device, randomized=True,
            potential_horizon_m=cfg.potential_horizon_m, timeout_penalty=cfg.timeout_penalty,
        )
        torch.cuda.synchronize(device)
        pack_ms = (time.perf_counter() - t_p0) * 1e3
        noise, explore = rollout_noise(cfg.steps, cfg.batch, device, 700_000 + seed * 100 + 1)
        anneal(opt0, cfg, 0.0)
        explore[..., 0] *= 1.35
        loss0, tm0 = _run_original_train_round_timed(m0, world, noise, explore, cfg, runners0, rng, device)
        tw1 = time.perf_counter()
        total_ms = pack_ms + tm0["gpu_total_ms"]
        saved_round1_weights["T0_eager"] = {k: v.detach().cpu().clone() for k, v in m0.state_dict().items()}
        variants_out["T0_eager"] = {
            "num_rounds_timed": 1,
            "note": "Single timed round (n=1) due to ~240 s eager round cost on 32-step BPTT; exact Round-1 reference.",
            "compile_time_s": 0.0,
            "capture_time_s": 0.0,
            "capture_time_measured_separately": False,
            "capture_time_status": "not_applicable_eager",
            "rounds": [
                {
                    "round": 1,
                    "is_warmup_or_capture": False,
                    "pack_worlds_ms": round(pack_ms, 2),
                    "collect_gae_ms": round(tm0["collect_gae_ms"], 2),
                    "optimize_ms": round(tm0["optimize_ms"], 2),
                    "total_ms": round(total_ms, 2),
                    "env_steps_per_sec": round(env_steps_per_round / (total_ms / 1e3), 1),
                    "metrics": loss0,
                    "telemetry": sampler.window_summary(tw0, tw1),
                }
            ],
            "steady_state_summary": {
                "n_rounds": 1,
                "pack_worlds_ms_mean": round(pack_ms, 2),
                "collect_gae_ms_mean": round(tm0["collect_gae_ms"], 2),
                "optimize_ms_mean": round(tm0["optimize_ms"], 2),
                "total_ms_mean": round(total_ms, 2),
                "total_ms_std": 0.0,
                "env_steps_per_sec": round(env_steps_per_round / (total_ms / 1e3), 1),
                "projected_200_rounds_min": round(total_ms * 200.0 / 60000.0, 2),
            },
        }
        print(
            f"    T0_eager r=1: pack={pack_ms:.1f}ms collect={tm0['collect_gae_ms']:.1f}ms "
            f"opt={tm0['optimize_ms']:.1f}ms total={total_ms:.1f}ms loss={loss0['loss']:.5f}",
            flush=True,
        )
        del m0, opt0, runners0, world
        gc.collect()
        torch.cuda.empty_cache()

    # T1 (Existing Window Graph), T2 (Hardened Graph), T3 (Hybrid Triton Rollout + Hardened Graph + Prefetch)
    for vname in ("T1_existing_window_graph", "T2_hardened_cuda_graph", "T3_hybrid_triton_rollout_hardened_graph"):
        print(f"  [P2] Running {vname} ({num_rounds} curriculum rounds)...", flush=True)
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(seed)
        model = DrosoNav().to(device)
        use_fast = vname != "T1_existing_window_graph"
        use_triton = vname == "T3_hybrid_triton_rollout_hardened_graph"
        use_prefetch = vname == "T3_hybrid_triton_rollout_hardened_graph"

        opt = create_capturable_optimizer(model, cfg, device) if use_fast else create_optimizer(model, cfg, device)
        runners = None if use_fast else configure_windows(model, opt, capture=True)
        trainer = (
            HardenedPPOGraphTrainer(model, opt, cfg, device, capture=True, triton_rollout=use_triton)
            if use_fast
            else None
        )

        # Pre-capture graphs on dummy round BEFORE timed r=1..num_rounds so Round 1 starts cleanly.
        # For T1_existing_window_graph, lazy capture happens inside Round 1 without a separate timer;
        # record capture_time_s = None (not_measured_separately) rather than subtracting a hardcoded baseline.
        compile_s = 0.0
        capture_s: float | None = None
        capture_measured_separately = False
        capture_status = "not_measured_separately"
        if trainer is not None:
            specs_d, rng_d = curriculum_batch(seed, 0, 1, cfg.batch)
            world_d = pack_worlds(
                specs_d, rng_d, cfg.steps, device, randomized=True,
                potential_horizon_m=cfg.potential_horizon_m, timeout_penalty=cfg.timeout_penalty,
            )
            noise_d, exp_d = rollout_noise(cfg.steps, cfg.batch, device, 700_000 + seed * 100 + 1)
            trainer._ensure_captured(world_d, noise_d, exp_d)
            compile_s = trainer.triton_compile_s
            capture_s = trainer.graph_capture_s
            capture_measured_separately = True
            capture_status = "measured_precapture_includes_warmup_excludes_first_replay"
            del world_d, noise_d, exp_d

        round_records: list[dict[str, Any]] = []
        prefetcher = ParallelWorldPrefetcher(max_workers=1) if use_prefetch else None
        pending_future = None
        pending_rng = None

        try:
            for r_idx in range(1, num_rounds + 1):
                fraction = (r_idx - 1) / max(1, 5 * cfg.rounds - 1)
                tw0 = time.perf_counter()
                t_p0 = time.perf_counter()
                if prefetcher is not None:
                    if pending_future is None:
                        specs, rng = curriculum_batch(seed, 0, r_idx, cfg.batch)
                        pending_future = prefetcher.submit(
                            specs, rng, cfg.steps, device, randomized=True,
                            potential_horizon_m=cfg.potential_horizon_m, timeout_penalty=cfg.timeout_penalty,
                        )
                        pending_rng = rng
                    world = prefetcher.resolve(pending_future, device)
                    rng = pending_rng
                    pending_future = None
                    # Immediately overlap next round's CPU world generation with this round's GPU work!
                    if r_idx < num_rounds:
                        next_specs, next_rng = curriculum_batch(seed, 0, r_idx + 1, cfg.batch)
                        pending_future = prefetcher.submit(
                            next_specs, next_rng, cfg.steps, device, randomized=True,
                            potential_horizon_m=cfg.potential_horizon_m, timeout_penalty=cfg.timeout_penalty,
                        )
                        pending_rng = next_rng
                else:
                    specs, rng = curriculum_batch(seed, 0, r_idx, cfg.batch)
                    world = pack_worlds(
                        specs, rng, cfg.steps, device, randomized=True,
                        potential_horizon_m=cfg.potential_horizon_m, timeout_penalty=cfg.timeout_penalty,
                    )
                torch.cuda.synchronize(device)
                pack_ms = (time.perf_counter() - t_p0) * 1e3

                noise, explore = rollout_noise(cfg.steps, cfg.batch, device, 700_000 + seed * 100 + r_idx)
                anneal(opt, cfg, fraction)
                explore[..., 0] *= 1.35 - 0.35 * fraction

                if trainer is not None:
                    loss = trainer.run_round(world, noise, explore, rng, record_timings=True)
                    tm = loss.pop("_timings_ms")
                else:
                    assert runners is not None
                    loss, tm = _run_original_train_round_timed(model, world, noise, explore, cfg, runners, rng, device)

                loss["actor_lr"] = get_optimizer_lr_float(opt.param_groups[0])
                adjust_actor_rate(opt, loss["approx_kl"])
                tw1 = time.perf_counter()
                total_ms = pack_ms + tm["gpu_total_ms"]
                is_first_t1_capture = (vname == "T1_existing_window_graph" and r_idx == 1)
                round_records.append(
                    {
                        "round": r_idx,
                        "is_warmup_or_capture": is_first_t1_capture,
                        "pack_worlds_ms": round(pack_ms, 2),
                        "collect_gae_ms": round(tm["collect_gae_ms"], 2),
                        "optimize_ms": round(tm["optimize_ms"], 2),
                        "total_ms": round(total_ms, 2),
                        "env_steps_per_sec": round(env_steps_per_round / (total_ms / 1e3), 1),
                        "metrics": loss,
                        "telemetry": sampler.window_summary(tw0, tw1),
                    }
                )
                print(
                    f"    {vname} r={r_idx}: pack={pack_ms:5.1f}ms collect={tm['collect_gae_ms']:6.1f}ms "
                    f"opt={tm['optimize_ms']:7.1f}ms total={total_ms:7.1f}ms loss={loss['loss']:.5f}",
                    flush=True,
                )
                if r_idx == 1:
                    saved_round1_weights[vname] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            saved_final_weights[vname] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        finally:
            if prefetcher is not None:
                prefetcher.close()

        # Steady-state rounds: exclude r=1 for T1 (includes first graph capture) and r=1 for T3 (unoverlapped first prefetch)
        steady = [rr for rr in round_records if rr["round"] >= 2]
        packs = [rr["pack_worlds_ms"] for rr in steady]
        cols = [rr["collect_gae_ms"] for rr in steady]
        opts = [rr["optimize_ms"] for rr in steady]
        tots = [rr["total_ms"] for rr in steady]
        tot_mean = float(np.mean(tots))
        tot_std = float(np.std(tots, ddof=1)) if len(tots) > 1 else 0.0

        variants_out[vname] = {
            "num_rounds_timed": len(round_records),
            "compile_time_s": round(compile_s, 3),
            "capture_time_s": round(capture_s, 3) if capture_s is not None else None,
            "capture_time_measured_separately": capture_measured_separately,
            "capture_time_status": capture_status,
            "round1_total_ms_with_first_capture": (
                round_records[0]["total_ms"]
                if vname == "T1_existing_window_graph" and round_records
                else None
            ),
            "rounds": round_records,
            "steady_state_summary": {
                "n_rounds": len(steady),
                "pack_worlds_ms_mean": round(float(np.mean(packs)), 2),
                "collect_gae_ms_mean": round(float(np.mean(cols)), 2),
                "optimize_ms_mean": round(float(np.mean(opts)), 2),
                "total_ms_mean": round(tot_mean, 2),
                "total_ms_std": round(tot_std, 2),
                "env_steps_per_sec": round(env_steps_per_round / (tot_mean / 1e3), 1),
                "projected_200_rounds_min": round(tot_mean * 200.0 / 60000.0, 2),
            },
        }
        del model, opt, runners, trainer
        gc.collect()
        torch.cuda.empty_cache()

    telem_summary = sampler.stop()

    # Compute speedups & exact multi-round weight/loss parity
    t1_steady = [rr["total_ms"] for rr in variants_out["T1_existing_window_graph"]["rounds"] if rr["round"] >= 2]
    t0_total = variants_out["T0_eager"]["steady_state_summary"]["total_ms_mean"] if "T0_eager" in variants_out else None

    for vname, vinfo in variants_out.items():
        ss = vinfo["steady_state_summary"]
        v_steady = [rr["total_ms"] for rr in vinfo["rounds"] if rr["round"] >= 2]
        sp_vs_t1 = (
            paired_ratio_of_means_ci(t1_steady, v_steady, seed=seed)
            if len(v_steady) == len(t1_steady)
            else {"point_estimate": t1_steady[0] / ss["total_ms_mean"], "ci95_low": None, "ci95_high": None}
        )
        sp_vs_t0 = (t0_total / ss["total_ms_mean"]) if t0_total else None
        vinfo["speedup_vs_t1_existing_graph"] = sp_vs_t1
        vinfo["speedup_vs_t0_eager"] = round(sp_vs_t0, 3) if sp_vs_t0 else None
        csv_rows.append(
            {
                "variant": vname,
                "n_steady_rounds": ss["n_rounds"],
                "compile_time_s": vinfo["compile_time_s"],
                "capture_time_s": "" if vinfo["capture_time_s"] is None else vinfo["capture_time_s"],
                "capture_time_status": vinfo.get("capture_time_status", ""),
                "pack_worlds_ms_mean": ss["pack_worlds_ms_mean"],
                "collect_gae_ms_mean": ss["collect_gae_ms_mean"],
                "optimize_ms_mean": ss["optimize_ms_mean"],
                "total_ms_mean": ss["total_ms_mean"],
                "total_ms_std": ss["total_ms_std"],
                "env_steps_per_sec": ss["env_steps_per_sec"],
                "speedup_vs_t0_eager": vinfo["speedup_vs_t0_eager"],
                "speedup_vs_t1_existing": round(sp_vs_t1["point_estimate"], 3),
                "projected_200_rounds_min": ss["projected_200_rounds_min"],
            }
        )

    parity: dict[str, Any] = {}
    if "T0_eager" in saved_round1_weights:
        for vn in ("T1_existing_window_graph", "T2_hardened_cuda_graph", "T3_hybrid_triton_rollout_hardened_graph"):
            parity[f"round1_{vn}_vs_T0_eager"] = _param_diff_summary(saved_round1_weights["T0_eager"], saved_round1_weights[vn])
    for vn in ("T2_hardened_cuda_graph", "T3_hybrid_triton_rollout_hardened_graph"):
        parity[f"round1_{vn}_vs_T1"] = _param_diff_summary(saved_round1_weights["T1_existing_window_graph"], saved_round1_weights[vn])
        parity[f"round{num_rounds}_{vn}_vs_T1"] = _param_diff_summary(saved_final_weights["T1_existing_window_graph"], saved_final_weights[vn])

    return {
        "experiment": "drosonav_p2_ppo_training_decomposition",
        "t0_comparison_scope": (
            "T0_eager is measured on Round 1 only (n=1); T1-T3 steady summaries average Rounds 2-5 (n=4). "
            "Ratios against T0 are observed ratios relative to T0 Round 1 and not steady-state T0 comparisons."
        ),
        "schedule": {
            "batch_envs": cfg.batch,
            "steps_per_round": cfg.steps,
            "env_steps_per_round": env_steps_per_round,
            "bptt_window": cfg.window,
            "epochs": cfg.epochs,
            "minibatch_lanes": cfg.minibatch_lanes,
            "optimizer_steps_per_round": cfg.epochs * (cfg.steps // cfg.window) * (cfg.batch // cfg.minibatch_lanes),
            "baseline_rollout_window": cfg.rollout_window,
            "hardened_rollout_window": cfg.window,
        },
        "pytorch_2_6_aotautograd_backward_capture_note": (
            "Manual torch.cuda.graph() capture around Triton-compiled 32-step BPTT backward in PyTorch 2.6 "
            "triggers 'CUDA error: operation would make the legacy stream depend on a capturing blocking stream' "
            "during Variable._execution_engine.run_backward. Accordingly, T3 pairs Triton+CUDAGraph for rollout "
            "collection (no_grad) with Hardened ATen CUDAGraph + in-graph capturable fused Adam for BPTT optimization."
        ),
        "variants": variants_out,
        "parity": parity,
        "telemetry_summary": telem_summary,
        "csv_rows": csv_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/cuda_graphs_benchmark"))
    parser.add_argument("--verify", type=Path, default=None, help="Verify SHA-256 provenance manifest (read-only)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 64])
    parser.add_argument("--p1-blocks", type=int, default=5)
    parser.add_argument("--p2-rounds", type=int, default=5)
    parser.add_argument("--skip-eager-p2", action="store_true")
    args = parser.parse_args(argv)

    if args.verify is not None:
        ok, errs, info = verify_provenance_manifest(args.verify)
        print(
            f"Provenance valid={ok} verified={info.get('verified', 0)}/{info.get('total', 0)} "
            f"run_id={info.get('run_id')} git={str(info.get('git_commit'))[:12]} dirty={info.get('git_dirty')}"
        )
        for e in errs:
            print(f"  ERROR: {e}")
        return 0 if ok else 2

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("CUDA device is required to run DrosoNav GPU benchmarks.")

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    repo_dir = Path(__file__).resolve().parents[1]
    env = collect_environment(device, repo_dir)
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_drosonav_cuda_bench"

    t_all = time.perf_counter()
    p1 = run_experiment_p1_inference(
        device,
        batch_sizes=list(args.batch_sizes),
        num_blocks=args.p1_blocks,
        seed=args.seed,
    )
    p2 = run_experiment_p2_training(
        device,
        num_rounds=args.p2_rounds,
        include_eager_round=not args.skip_eager_p2,
        seed=args.seed,
    )
    total_wall_s = round(time.perf_counter() - t_all, 2)

    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    p1_csv_rows = p1.pop("csv_rows")
    p2_csv_rows = p2.pop("csv_rows")

    artifacts: list[dict[str, Any]] = []

    env_meta = write_json_lf(out_dir / "environment.json", env)
    artifacts.append({"role": "environment", "relative_path": "environment.json", **env_meta})

    p1_meta = write_json_lf(out_dir / "p1_inference_tail_latency.json", p1)
    artifacts.append({"role": "p1_raw_json", "relative_path": "p1_inference_tail_latency.json", **p1_meta})

    p1_csv_meta = write_csv_lf(out_dir / "p1_inference_tail_latency.csv", list(p1_csv_rows[0].keys()), p1_csv_rows)
    artifacts.append({"role": "p1_summary_csv", "relative_path": "p1_inference_tail_latency.csv", **p1_csv_meta})

    p2_meta = write_json_lf(out_dir / "p2_ppo_training_decomposition.json", p2)
    artifacts.append({"role": "p2_raw_json", "relative_path": "p2_ppo_training_decomposition.json", **p2_meta})

    p2_csv_meta = write_csv_lf(out_dir / "p2_ppo_training_decomposition.csv", list(p2_csv_rows[0].keys()), p2_csv_rows)
    artifacts.append({"role": "p2_summary_csv", "relative_path": "p2_ppo_training_decomposition.csv", **p2_csv_meta})

    manifest = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "run_id": run_id,
        "utc_timestamp": env["utc_timestamp"],
        "git_commit": env["git_commit"],
        "git_dirty": env["git_dirty"],
        "git_branch": env["git_branch"],
        "git_source": env["git_source"],
        "seed": args.seed,
        "device": str(device),
        "total_duration_s": total_wall_s,
        "artifacts": artifacts,
    }
    write_json_lf(out_dir / PROVENANCE_FILENAME, manifest)
    ok, errs, info = verify_provenance_manifest(out_dir)
    print(f"Benchmark completed in {total_wall_s}s. Provenance valid={ok} ({info['verified']}/{info['total']})", flush=True)
    if not ok:
        for e in errs:
            print(f"  ERROR: {e}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
