"""Turnkey resumable RTX 3090 / A100 workstation suite for DrosoNav v2.

Phases:
  preflight : Run pytest, verify frozen Go2-W replay, and lock the unseen blind300 protocol before training.
  train     : Equal-budget (200-round / 3.28M transitions) v2 training with 0-200 ms action-delay DR.
  evaluate  : Evaluate all endpoints (+ v1 reference) on blind300 (6000311/6000419/6000523),
              confirmatory200 (5000113/5000227), heldout100 (4000079), 0/100/200 ms delay sweeps, and Pilot24 timing.
  analyze   : Run stratified 150-layout cluster bootstrap (10,000 draws), Holm correction, Wilcoxon clearance tests,
              submode/collision tables, and generate v2_summary.json + V2_REPORT.md.
  all       : Execute preflight -> train -> evaluate -> analyze in sequence (100% resumable).
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.stats import wilcoxon

from channel_competition.paper_worlds import (
    BLIND_CONFIRM_SEEDS_V2,
    CONFIRMATORY_SEEDS_V1,
    HELDOUT_LAYOUT_SEED,
)

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = Path("runs/drosonav_v2")
REFERENCE_V1_DIR = REPO / "channel_competition/models/flynav_core"

FULL_COHORT = (
    "flynav_core_v2",
    "flynav_core_v2_retrain_undirected_yield",
    "flynav_core_v2_retrain_no_retreat_turn",
    "flynav_core_v2_retrain_single_timescale",
    "gru_m2_maxpool_large",
    "gru_m2_large",
    "gru_m2_matched",
    "cfc_m2_matched",
)

CORE_COHORT = (
    "flynav_core_v2",
    "flynav_core_v2_retrain_undirected_yield",
    "flynav_core_v2_retrain_no_retreat_turn",
    "gru_m2_maxpool_large",
    "gru_m2_large",
    "cfc_m2_matched",
)

DELAY_METHODS = ("flynav_core_v2", "gru_m2_maxpool_large", "gru_m2_large", "cfc_m2_matched")
DELAY_STEPS = (0, 5, 10)  # 0 ms, 100 ms, 200 ms at 50 Hz MuJoCo stepping


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_cmd(args: list[str], log_path: Path | None = None) -> None:
    print(">>", " ".join(args), flush=True)
    if log_path is None:
        subprocess.run(args, cwd=REPO, check=True)
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(f"\n=== {datetime.now(timezone.utc).isoformat()} ===\n$ {' '.join(args)}\n")
        stream.flush()
        subprocess.run(args, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, check=True)


def lock_protocol(root: Path, methods: tuple[str, ...], seeds: tuple[int, ...], rounds_per_stage: int, action_delay_max: int) -> Path:
    proto_path = root / "v2_protocol.json"
    spec = dict(
        protocol="DrosoNav v2 blind300 confirmation",
        locked_at_utc=datetime.now(timezone.utc).isoformat(),
        profile="v2",
        rounds_per_stage=rounds_per_stage,
        total_rounds=5 * rounds_per_stage,
        transitions_per_seed=5 * rounds_per_stage * 64 * 256,
        updates_per_seed=5 * rounds_per_stage * 4 * (256 // 32) * (64 // 32),
        action_delay_max_ticks=action_delay_max,
        selection="fixed final checkpoint (round_200.pt), zero test peeking",
        methods=list(methods),
        reference_method="flynav_core_v2",
        training_seeds=list(seeds),
        blind_confirm_seeds=list(BLIND_CONFIRM_SEEDS_V2),
        dev_confirm_seeds=list(CONFIRMATORY_SEEDS_V1),
        historical_seed=HELDOUT_LAYOUT_SEED,
        delay_sweep_steps=list(DELAY_STEPS),
        bootstrap_draws=10000,
        bootstrap_rng_seed=101,
        holm_family=[m for m in methods if m != "flynav_core_v2"],
    )
    if not proto_path.exists():
        save_json(proto_path, spec)
    return proto_path


def phase_preflight(root: Path, methods: tuple[str, ...], seeds: tuple[int, ...], rounds_per_stage: int, action_delay_max: int) -> None:
    print("[Phase 0] Running pytest and frozen Go2-W replay verification...", flush=True)
    run_cmd([sys.executable, "-m", "pytest", "-q"], root / "logs/preflight_pytest.log")
    run_cmd([sys.executable, "-m", "channel_competition.go2w_field_verify", "deployment/first_trial"],
            root / "logs/preflight_replay.log")
    proto = lock_protocol(root, methods, seeds, rounds_per_stage, action_delay_max)
    print(f"[Phase 0] Preflight passed. Protocol locked at {proto}", flush=True)


def phase_train(root: Path, methods: tuple[str, ...], seeds: tuple[int, ...], rounds_per_stage: int,
                action_delay_max: int, device: str, eager: bool) -> None:
    models_dir = root / "trained_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for method in methods:
        for seed in seeds:
            target = models_dir / f"{method}_s{seed}.pt"
            if target.is_file():
                print(f"[Phase 1] Skipping completed endpoint {target.name}", flush=True)
                continue
            cmd = [
                sys.executable, "-u", "-m", "channel_competition.train_e2e",
                "--profile", "v2",
                "--action-delay-max", str(action_delay_max),
                "--rounds", str(rounds_per_stage),
                "--models", method,
                "--seeds", str(seed),
                "--output", str(root),
                "--device", device,
                "--resume",
            ]
            if eager:
                cmd.append("--eager")
            print(f"[Phase 1] Training {method} seed={seed} ({5 * rounds_per_stage} rounds)...", flush=True)
            run_cmd(cmd, root / f"logs/train_{method}_s{seed}.log")
    print("[Phase 1] All scheduled training endpoints complete.", flush=True)


def verify_endpoints(models_dir: Path, methods: tuple[str, ...], seeds: tuple[int, ...], rounds_per_stage: int) -> list[str]:
    import torch

    expected_round = 5 * rounds_per_stage
    expected_steps = expected_round * 64 * 256
    ready = []
    for method in methods:
        for seed in seeds:
            key = f"{method}_s{seed}"
            path = models_dir / f"{key}.pt"
            if not path.is_file():
                raise FileNotFoundError(f"Missing trained endpoint: {path}")
            obj = torch.load(path, map_location="cpu", weights_only=True)
            t = obj["training"]
            assert (t["method"], t["seed"], obj["round_index"], t["environment_steps"], t.get("profile")) == (
                method, seed, expected_round, expected_steps, "v2"
            ), f"Budget/profile mismatch in {path}: {t}"
            ready.append(key)
    return ready


def phase_evaluate(root: Path, methods: tuple[str, ...], seeds: tuple[int, ...], rounds_per_stage: int,
                   workers: int, backend: str, skip_dev: bool, skip_delay: bool, skip_timing: bool) -> None:
    models_dir = root / "trained_models"
    learned = verify_endpoints(models_dir, methods, seeds, rounds_per_stage)

    # Link/copy frozen v1 flynav_core_s101/202/303 into an evaluation directory for apples-to-apples v1 vs v2 comparison
    v1_refs = []
    for seed in seeds:
        ref_src = REFERENCE_V1_DIR / f"flynav_core_s{seed}.pt"
        if ref_src.is_file():
            dst = models_dir / ref_src.name
            if not dst.exists():
                dst.write_bytes(ref_src.read_bytes())
            v1_refs.append(f"flynav_core_s{seed}")
    all_controllers = learned + v1_refs

    # 1. Primary locked blind300 confirmation suite (150 unseen base layouts = 900 eps/method for 3 seeds)
    for layout_seed in BLIND_CONFIRM_SEEDS_V2:
        out_dir = root / "eval_blind300" / f"layout_{layout_seed}"
        print(f"[Phase 2] Evaluating blind layout_seed={layout_seed} ({len(all_controllers)} controllers)...", flush=True)
        run_cmd([
            sys.executable, "-u", "-m", "channel_competition.paper_benchmark",
            "--suite", "heldout100", "--layout-seed", str(layout_seed),
            "--workers", str(workers), "--backend", backend, "--resume",
            "--models", str(models_dir), "--output", str(out_dir),
            "--controllers", *all_controllers,
        ], root / f"logs/eval_blind_{layout_seed}.log")

    # 2. Dev comparison on v1 confirmatory200 (5000113, 5000227) and historical heldout100 (4000079)
    if not skip_dev:
        for layout_seed in (*CONFIRMATORY_SEEDS_V1, HELDOUT_LAYOUT_SEED):
            out_dir = root / "eval_dev" / f"layout_{layout_seed}"
            print(f"[Phase 2] Evaluating dev/historical layout_seed={layout_seed}...", flush=True)
            run_cmd([
                sys.executable, "-u", "-m", "channel_competition.paper_benchmark",
                "--suite", "heldout100", "--layout-seed", str(layout_seed),
                "--workers", str(workers), "--backend", backend, "--resume",
                "--models", str(models_dir), "--output", str(out_dir),
                "--controllers", *all_controllers,
            ], root / f"logs/eval_dev_{layout_seed}.log")

    # 3. Closed-loop 3D MuJoCo 0/100/200 ms delay robustness sweep on heldout100
    if not skip_delay:
        delay_ctrls = [f"{m}_s{s}" for m in DELAY_METHODS if m in methods for s in seeds] + v1_refs
        for delay_steps in DELAY_STEPS:
            delay_ms = delay_steps * 20
            out_dir = root / "eval_delay" / f"delay_{delay_ms}ms"
            print(f"[Phase 2] Evaluating closed-loop delay={delay_ms}ms ({delay_steps} steps)...", flush=True)
            run_cmd([
                sys.executable, "-u", "-m", "channel_competition.paper_benchmark",
                "--suite", "heldout100", "--layout-seed", str(HELDOUT_LAYOUT_SEED),
                "--command-delay-steps", str(delay_steps),
                "--workers", str(workers), "--backend", backend, "--resume",
                "--models", str(models_dir), "--output", str(out_dir),
                "--controllers", *delay_ctrls,
            ], root / f"logs/eval_delay_{delay_ms}ms.log")

    # 4. Single-core Pilot24 latency profiling
    if not skip_timing:
        timing_out = root / "pilot24_v2_latency.json"
        if not timing_out.is_file():
            timing_ctrls = [
                "flynav_core",
                *[f"flynav_core_s{s}" for s in seeds if s != 101 and (REFERENCE_V1_DIR / f"flynav_core_s{s}.pt").is_file()],
                *[f"{m}_s{s}" for m in ("flynav_core_v2", "gru_m2_maxpool_large", "gru_m2_large", "cfc_m2_matched")
                  if m in methods for s in seeds],
            ]
            timing_cmd = [
                sys.executable, "-u", "-m", "channel_competition.paper_latency",
                "--models", str(models_dir), "--reference-models", str(REFERENCE_V1_DIR),
                "--workers", "1", "--pin-performance-core", "--backend", backend,
                "--output", str(timing_out), "--controllers", *timing_ctrls,
            ]
            if hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) != 1:
                cpu = min(os.sched_getaffinity(0))
                timing_cmd = ["taskset", "-c", str(cpu), *timing_cmd]
            print("[Phase 2] Running single-core Pilot24 timing...", flush=True)
            run_cmd(timing_cmd, root / "logs/pilot24_timing.log")


def _cluster_bootstrap(rows: list[dict], ref_method: str, comp_methods: list[str],
                       n_draws: int = 10000, rng_seed: int = 101) -> dict:
    """Family-stratified cluster bootstrap over independent (layout_seed, family, pair) base layouts."""
    by_cluster_method: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    families = defaultdict(list)
    for r in rows:
        method = r["preset"].rsplit("_s", 1)[0]
        cid = (r["layout_seed"], r["family"], r["layout_pair"])
        by_cluster_method[cid][method].append(r)
    for cid in sorted(by_cluster_method):
        families[cid[1]].append(cid)

    all_methods = [ref_method, *comp_methods]
    cids = [cid for fam in sorted(families) for cid in families[fam]]
    fam_slices = []
    offset = 0
    for fam in sorted(families):
        k = len(families[fam])
        fam_slices.append((offset, offset + k))
        offset += k

    # Matrix of shape (n_methods, n_clusters): mean safe_completed and mean min_clearance_m per base layout
    pass_mat = np.zeros((len(all_methods), len(cids)), dtype=np.float64)
    clr_mat = np.zeros((len(all_methods), len(cids)), dtype=np.float64)
    for mi, m in enumerate(all_methods):
        for ci, cid in enumerate(cids):
            eps = by_cluster_method[cid][m]
            pass_mat[mi, ci] = np.mean([float(e["safe_completed"]) for e in eps])
            clr_mat[mi, ci] = np.mean([float(e["min_clearance_m"]) for e in eps])

    rng = np.random.default_rng(rng_seed)
    boot_pass = np.zeros((len(all_methods), n_draws), dtype=np.float64)
    for d in range(n_draws):
        idx = np.concatenate([rng.integers(lo, hi, size=hi - lo) for lo, hi in fam_slices])
        boot_pass[:, d] = pass_mat[:, idx].mean(axis=1)

    abs_rates = {}
    for mi, m in enumerate(all_methods):
        pt = float(pass_mat[mi].mean() * 100.0)
        lo, hi = np.percentile(boot_pass[mi] * 100.0, [2.5, 97.5])
        abs_rates[m] = dict(pass_rate_pct=pt, ci_pct=[float(lo), float(hi)],
                            mean_clearance_mm=float(clr_mat[mi].mean() * 1000.0))

    contrasts = {}
    raw_ps = []
    for mi, m in enumerate(comp_methods, 1):
        obs_diff = float((pass_mat[mi].mean() - pass_mat[0].mean()) * 100.0)
        diffs = (boot_pass[mi] - boot_pass[0]) * 100.0
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        centered = diffs - obs_diff
        p_raw = float((np.sum(np.abs(centered) >= abs(obs_diff) - 1e-12) + 1) / (n_draws + 1))
        clr_diffs = clr_mat[mi] - clr_mat[0]
        nz = clr_diffs[np.abs(clr_diffs) > 1e-12]
        p_clr = float(wilcoxon(nz).pvalue) if len(nz) else 1.0
        contrasts[m] = dict(
            diff_pp=obs_diff, ci_pp=[float(lo), float(hi)], p_raw=p_raw,
            clearance_diff_mm=float(clr_diffs.mean() * 1000.0), p_clearance_wilcoxon=p_clr,
        )
        raw_ps.append((m, p_raw))

    # Holm-Bonferroni adjustment across comp_methods
    ordered = sorted(raw_ps, key=lambda x: x[1])
    k = len(ordered)
    running_max = 0.0
    for rank, (m, p) in enumerate(ordered):
        adj = min(1.0, max(running_max, p * (k - rank)))
        running_max = adj
        contrasts[m]["p_holm"] = adj

    return dict(n_base_layouts=len(cids), absolute=abs_rates, contrasts_vs_ref=contrasts)


def summarize_suite(folder: Path, seeds: tuple[int, ...], ref_method: str) -> dict | None:
    rows = []
    for layout_seed in seeds:
        path = folder / f"layout_{layout_seed}" / "benchmark_summary.json"
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        for ep in data["episodes"]:
            rows.append(dict(ep, layout_seed=layout_seed))
    methods = sorted({r["preset"].rsplit("_s", 1)[0] for r in rows})
    if ref_method not in methods:
        return None
    comp = [m for m in methods if m != ref_method]
    stats = _cluster_bootstrap(rows, ref_method, comp)
    by_method = {}
    for m in methods:
        sub = [r for r in rows if r["preset"].rsplit("_s", 1)[0] == m]
        by_pat = defaultdict(lambda: [0, 0])
        actors = Counter()
        for r in sub:
            by_pat[r["pattern"]][0] += int(r["safe_completed"])
            by_pat[r["pattern"]][1] += 1
            if r["collision"] and r.get("contact_events"):
                ev = r["contact_events"][0]
                a = ev["pair"][1] or ev["bodies"][1]
                key = next((t for t in ("wall", "crossing", "arc", "cut_in", "rear") if t in a), a)
                actors[key] += 1
        by_method[m] = dict(
            passed=sum(r["safe_completed"] for r in sub),
            total=len(sub),
            collisions=sum(r["collision"] for r in sub),
            timeouts=sum(r["timeout"] for r in sub),
            boundary=sum(r["boundary"] for r in sub),
            fallen=sum(r["fallen"] for r in sub),
            mean_clearance_mm=float(np.mean([r["min_clearance_m"] for r in sub]) * 1000.0),
            params=sub[0]["params"],
            by_pattern={k: f"{v[0]}/{v[1]}" for k, v in sorted(by_pat.items())},
            collision_actors=dict(actors),
        )
    return dict(layout_seeds=list(seeds), total_episodes=len(rows), methods=by_method, inference=stats)


def phase_analyze(root: Path) -> None:
    report = dict(generated_at_utc=datetime.now(timezone.utc).isoformat())
    report["blind300"] = summarize_suite(root / "eval_blind300", BLIND_CONFIRM_SEEDS_V2, "flynav_core_v2")
    report["dev_confirmatory200"] = summarize_suite(root / "eval_dev", CONFIRMATORY_SEEDS_V1, "flynav_core_v2")
    report["dev_heldout100"] = summarize_suite(root / "eval_dev", (HELDOUT_LAYOUT_SEED,), "flynav_core_v2")

    delay_table = {}
    for steps in DELAY_STEPS:
        ms = steps * 20
        path = root / "eval_delay" / f"delay_{ms}ms" / "benchmark_summary.json"
        if path.is_file():
            eps = json.loads(path.read_text(encoding="utf-8"))["episodes"]
            by_m = defaultdict(list)
            for e in eps:
                by_m[e["preset"].rsplit("_s", 1)[0]].append(e["safe_completed"])
            delay_table[f"{ms}ms"] = {m: f"{sum(v)}/{len(v)} ({100*sum(v)/len(v):.1f}%)" for m, v in sorted(by_m.items())}
    report["delay_sweep"] = delay_table

    save_json(root / "v2_summary.json", report)

    lines = ["# DrosoNav v2 Experiment Report", ""]
    for title, key in (("Primary Locked Blind Confirmation (blind300: 150 unseen base layouts)", "blind300"),
                       ("Development Comparison on v1 confirmatory200 (5000113 + 5000227)", "dev_confirmatory200"),
                       ("Historical heldout100 (4000079)", "dev_heldout100")):
        sec = report.get(key)
        if not sec:
            continue
        lines.extend([
            f"## {title}", "",
            "| Method | Params | Pass | Rate % [95% CI] | Δ vs v2 pp [95% CI] | p_raw / p_holm | Col / TO / Bnd | Clr (mm) |",
            "|---|---:|---:|---|---|---|---|---:|",
        ])
        inf = sec["inference"]
        for m in ["flynav_core_v2", *[k for k in sorted(sec["methods"]) if k != "flynav_core_v2"]]:
            info = sec["methods"][m]
            ab = inf["absolute"][m]
            if m == "flynav_core_v2":
                delta_s, p_s = "Ref", "—"
            else:
                c = inf["contrasts_vs_ref"][m]
                delta_s = f"{c['diff_pp']:+.2f} [{c['ci_pp'][0]:+.2f}, {c['ci_pp'][1]:+.2f}]"
                p_s = f"{c['p_raw']:.4f} / {c['p_holm']:.4f}"
            lines.append(
                f"| `{m}` | {info['params']} | {info['passed']}/{info['total']} | "
                f"{ab['pass_rate_pct']:.2f} [{ab['ci_pct'][0]:.2f}, {ab['ci_pct'][1]:.2f}] | "
                f"{delta_s} | {p_s} | {info['collisions']} / {info['timeouts']} / {info['boundary']} | "
                f"{info['mean_clearance_mm']:.1f} |"
            )
        lines.append("")
        # Submode table
        pats = sorted(next(iter(sec["methods"].values()))["by_pattern"])
        ordered_m = ["flynav_core_v2", *[k for k in sorted(sec["methods"]) if k != "flynav_core_v2"]]
        lines.append("| Submode | " + " | ".join(f"`{m}`" for m in ordered_m) + " |")
        lines.append("|---|" + "|".join("---:" for _ in ordered_m) + "|")
        for pat in pats:
            lines.append("| " + pat + " | " + " | ".join(sec["methods"][m]["by_pattern"][pat] for m in ordered_m) + " |")
        lines.append("")

    if delay_table:
        lines.extend(["## Closed-Loop 3D MuJoCo Command-Delay Sweep (heldout100)", ""])
        ms_keys = list(delay_table)
        ms_methods = sorted({m for d in delay_table.values() for m in d})
        lines.append("| Method | " + " | ".join(ms_keys) + " |")
        lines.append("|---|" + "|".join("---:" for _ in ms_keys) + "|")
        for m in ms_methods:
            lines.append("| `" + m + "` | " + " | ".join(delay_table[k].get(m, "—") for k in ms_keys) + " |")
        lines.append("")

    (root / "V2_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Phase 3] Analysis written to {root / 'v2_summary.json'} and {root / 'V2_REPORT.md'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "train", "evaluate", "analyze", "all"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--cohort", choices=("full", "core"), default="full")
    parser.add_argument("--methods", nargs="+", default=None, help="Explicit subset of methods to run")
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    parser.add_argument("--rounds-per-stage", type=int, default=40, help="Rounds per stage (5*40=200 total rounds)")
    parser.add_argument("--action-delay-max", type=int, default=1, help="Max legged command delay ticks during training (1=100ms)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--backend", choices=("openvino", "onnxruntime"), default="openvino")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--skip-dev", action="store_true")
    parser.add_argument("--skip-delay", action="store_true")
    parser.add_argument("--skip-timing", action="store_true")
    args = parser.parse_args()

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[var] = "1"
    root = args.root if args.root.is_absolute() else (REPO / args.root)
    root.mkdir(parents=True, exist_ok=True)
    methods = tuple(args.methods) if args.methods else (FULL_COHORT if args.cohort == "full" else CORE_COHORT)
    seeds = tuple(args.seeds)

    if args.phase in ("preflight", "all"):
        phase_preflight(root, methods, seeds, args.rounds_per_stage, args.action_delay_max)
    if args.phase in ("train", "all"):
        phase_train(root, methods, seeds, args.rounds_per_stage, args.action_delay_max, args.device, args.eager)
    if args.phase in ("evaluate", "all"):
        phase_evaluate(root, methods, seeds, args.rounds_per_stage, args.workers, args.backend,
                       args.skip_dev, args.skip_delay, args.skip_timing)
    if args.phase in ("analyze", "all"):
        phase_analyze(root)


if __name__ == "__main__":
    main()
