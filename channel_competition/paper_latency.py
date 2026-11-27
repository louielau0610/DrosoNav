"""Time complete controller decisions serially on all 24 paired pilot layouts."""

import argparse
import json
import os
from pathlib import Path


def pin_performance_core():
    """Record a Linux taskset binding or bind Windows to its highest available CPU class."""
    if hasattr(os, "sched_getaffinity"):
        allowed = os.sched_getaffinity(0)
        if len(allowed) != 1:
            raise ValueError("Run the Linux timing process with taskset -c and one allocated CPU")
        return dict(logical_processor=next(iter(allowed)), binding="Linux taskset")
    import ctypes
    import struct
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    process = wintypes.HANDLE(-1)
    allowed = ctypes.c_size_t()
    system = ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(process, ctypes.byref(allowed), ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    size = wintypes.ULONG()
    kernel.GetSystemCpuSetInformation(None, 0, ctypes.byref(size), process, 0)
    buffer = ctypes.create_string_buffer(size.value)
    if not kernel.GetSystemCpuSetInformation(buffer, size, ctypes.byref(size), process, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    entries = []
    offset = 0
    while offset < size.value:
        length, kind = struct.unpack_from("<II", buffer, offset)
        if kind == 0:
            group, logical, core, _, _, efficiency, flags = struct.unpack_from("<HBBBBBB", buffer, offset+12)
            if group == 0 and allowed.value & (1 << logical) and (flags & 2 == 0 or flags & 4):
                entries.append((efficiency, logical))
        offset += length
    highest = max(efficiency for efficiency, _ in entries)
    logical = min(logical for efficiency, logical in entries if efficiency == highest)
    if not kernel.SetProcessAffinityMask(process, ctypes.c_size_t(1 << logical)):
        raise ctypes.WinError(ctypes.get_last_error())
    return dict(logical_processor=logical, efficiency_class=highest,
                classes=sorted(set(efficiency for efficiency, _ in entries)))


def measure(models, output, *, pin_core=False, backend="onnxruntime", include_ablations=False,
            controllers=None, reference_models=None):
    # Set native thread pools before importing NumPy, PyTorch or MuJoCo.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    affinity = pin_performance_core() if pin_core else None
    import platform
    from importlib.metadata import version
    import onnxruntime
    import numpy as np
    import torch
    from channel_competition.bio_navigation import DEFAULT_CHECKPOINT
    from channel_competition.paper_benchmark import _run_one, benchmark_suite, resolve_controller, FORMAL_BASELINES, CORE_ABLATIONS
    from channel_competition.paper_statistics import wilcoxon_pair
    from common.experiment import save_json

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cases = benchmark_suite()
    directory = "latency_pilot24_pinned" if pin_core else "latency_pilot24"
    if controllers is not None:
        directory = "pilot24" if pin_core else "pilot24_unpinned"
    runtime = output.parent / directory / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    learned = ("flynav_core", "gru_matched", "gru_large")
    methods = (*learned, *(m+"_eager" for m in learned), *FORMAL_BASELINES)
    if backend == "openvino":
        methods = (*methods, "flynav_core_ort")
    if include_ablations:
        methods = (*methods, *CORE_ABLATIONS, "flynav_core_u4_s101", "flynav_core_u16_s101")
    if controllers is not None:
        methods = tuple(controllers)
        if "flynav_core" not in methods:
            raise ValueError("Include flynav_core (reference seed 101) for paired timing")
    presets = {}
    for method in methods:
        if method.endswith("_eager"):
            preset = dict(presets[method.removesuffix("_eager")])
            preset.pop("controller_runtime")
        elif method == "flynav_core_ort":
            preset = dict(presets["flynav_core"], controller_backend="onnxruntime")
        else:
            key = method + "_s101" if method in learned else method
            directory = reference_models if reference_models and key in (
                "flynav_core_s101", "flynav_core_s202", "flynav_core_s303") else models
            preset = dict(resolve_controller(key, directory, runtime, False, telemetry=False, backend=backend))
        presets[method] = preset
    samples = {name: dict(decisions=[], policy=[], episodes=[]) for name in methods}
    for i, case in enumerate(cases):
        # Rotate the serial ordering across layouts to distribute thermal drift.
        offset = i % len(methods)
        for method in methods[offset:] + methods[:offset]:
            row = _run_one((runtime.parent, case, method, DEFAULT_CHECKPOINT, presets[method]))
            trace = json.loads(Path(row["neural_trace"]).read_text(encoding="utf-8"))
            sample = samples[method]
            sample["decisions"].extend(t["decision_ms"] for t in trace)
            sample["policy"].extend(t["policy_ms"] for t in trace if "policy_ms" in t)
            sample["episodes"].append(dict(case=row["case"], decisions=row["decisions"], source=row["neural_trace"],
                                           safe_completed=row["safe_completed"], collision=row["collision"],
                                           mean_ms=row["mean_ms"], p95_ms=row["p95_ms"],
                                           **({"infeasible_decisions": row["infeasible_decisions"]}
                                              if "infeasible_decisions" in row else {})))
    def summary(values):
        values = np.asarray(values)
        over = int(np.count_nonzero(values > 100.))
        return dict(n=len(values), mean_ms=float(np.mean(values)), p95_ms=float(np.quantile(values, 0.95)),
                    over_100_ms=over, over_100_ms_rate=over / len(values))

    results = {}
    for method, sample in samples.items():
        if presets[method].get("controller_runtime"):
            engine = "OpenVINO CPU FP32 (ONNX)" if presets[method]["controller_backend"] == "openvino" else "ONNX Runtime CPU"
        else:
            engine = "PyTorch eager" if method.endswith("_eager") or method in ("v37", "v38_full") else "NumPy"
        results[method] = dict(**summary(sample["decisions"]), episodes=sample["episodes"], backend=engine,
                               policy_only=summary(sample["policy"]) if sample["policy"] else None)
        print(method, results[method]["mean_ms"], results[method]["p95_ms"], flush=True)
    reference = {v["case"]:v["mean_ms"] for v in results["flynav_core"]["episodes"]}
    pairs = {}
    for case in cases:
        name = case["spec"]["name"]
        base, side = name.rsplit("_", 1)
        pairs.setdefault(base, {})[side] = name
    paired_tests = {}
    for method, result in results.items():
        if method != "flynav_core":
            rows = result["episodes"]
            other = {v["case"]: v["mean_ms"] for v in rows}
            def mirror_means(means):
                return [(means[sides["L"]] + means[sides["R"]]) / 2 for sides in pairs.values()]
            paired_tests[method] = dict(
                all_24_layouts=wilcoxon_pair(list(reference.values()), [other[k] for k in reference]),
                base_12_mirror_pairs=wilcoxon_pair(mirror_means(reference), mirror_means(other)))
    pooled = {}
    if controllers is not None:
        for method in methods:
            base = method.rsplit("_s", 1)[0] if method.endswith(("_s101", "_s202", "_s303", "_s404", "_s505")) else method
            pooled.setdefault(base, []).extend(samples[method]["decisions"])
    save_json(output, dict(workers=1, native_threads=1, affinity=affinity, methods=results, paired_vs_core=paired_tests,
                           pooled_decisions={k: summary(v) for k, v in pooled.items()},
                           mirror_pairs=pairs, pairing="Two-sided Wilcoxon on each of 24 case means and on the 12 equally weighted mirror-pair means.",
                           onnx_outputs="command and recurrent state", processor=platform.processor(),
                           torch_version=str(torch.__version__), ort_version=onnxruntime.__version__,
                           openvino_version=version("openvino") if backend == "openvino" else None,
                           scope="All decision ticks including causal encoding, across all 24 pilot layouts. "
                                 "One controller at a time with rotating serial order. Estimator, held commands, "
                                 "serialization and model loading are outside the timer."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1,), default=1)
    parser.add_argument("--backend", choices=("onnxruntime", "openvino"), default="onnxruntime")
    parser.add_argument("--include-ablations", action="store_true")
    parser.add_argument("--controllers", nargs="+", help="Time only these controllers in rotating order")
    parser.add_argument("--reference-models", type=Path, help="Directory of the frozen FlyNavCore timing weights")
    parser.add_argument("--pin-performance-core", action="store_true",
                        help="Pin all methods to the same Windows performance-class logical processor")
    args = parser.parse_args()
    measure(args.models, args.output, pin_core=args.pin_performance_core, backend=args.backend,
            include_ablations=args.include_ablations, controllers=args.controllers, reference_models=args.reference_models)
