"""Aggregate Phase 1 outcomes and retain mechanism case trajectories."""
from pathlib import Path
import numpy as np
from channel_competition.rss_p1_summary import FAMILIES, compare, ordered_runs
from concurrent.futures import ProcessPoolExecutor

from channel_competition.bio_navigation import DEFAULT_CHECKPOINT
from channel_competition.paper_benchmark import SUPPLEMENT_LESIONS, _run_one, resolve_controller
from channel_competition.policy_runtime import CORE_ACTIVITY
from workstation.perfect_common import BLIND, CLASSICAL, FROZEN, HELD, MODELS, RNN, ROOT, SEEDS, read, seeded, write
from workstation.perfect_stats import buckets, detailed, load_suite, paired, pass_ci

FULL = "flynav_core_v2"


def summarize_delay():
    out = {}
    for d in (0,5,10,12,15):
        entry = {}
        for method in (FULL, *RNN, "flynav_core", *CLASSICAL[:2]):
            if method in CLASSICAL and d == 15:
                continue
            names = ([method] if method in CLASSICAL else
                     seeded(method, SEEDS[:3] if method == "flynav_core" else SEEDS))
            folder = ROOT / "t1" / f"delay_{d}"
            if d < 12 and method not in ("gru_m2_matched", *CLASSICAL):
                folder = FROZEN / "eval_delay" / f"delay_{20*d}ms"
            if d == 0 and method in CLASSICAL:
                folder = Path("runs/paper_v3/heldout100")
            rows = load_suite(folder, HELD, names, d)
            entry[method] = dict(source=str(folder), **pass_ci(rows))
        out[str(d*20)] = entry
    write(ROOT / "t1_delay_extended.json", dict(layout_seed=HELD, bootstrap_draws=10000,
          bootstrap_seed=101, added_command_delay_ms=out))


def mechanism(full, lesions):
    folder = (ROOT / "t1" / "mechanism").resolve()
    runtime = folder / "runtime"
    runtime.mkdir(exist_ok=True, parents=True)
    history = Path("runs/paper_v3/figures/mechanism_cases.json")
    prior = read(history)["selected"] if history.exists() else {}
    names = [f"{FULL}_s101","v2_global_clamp_s101", CLASSICAL[0]]
    cases = {c["spec"]["name"]: c for c in read((ROOT/"t1/lesions/manifest.json"))["cases"]}
    paired_rows = [{r["case"]:r for r in group if r["preset"]==name}
                   for group,name in zip((full,lesions),names)]
    records = {}
    activities = (*CORE_ACTIVITY,"yield_retreat","yield_turn")
    jobs = []
    for pattern in ("arc", "rear"):
        available = sorted(k for k,c in cases.items() if c["spec"]["pattern"]==pattern)
        eligible = [k for k in available if paired_rows[0][k]["safe_completed"] and paired_rows[1][k]["collision"]]
        old = prior.get(pattern, {}).get("case")
        passed=[k for k in available if paired_rows[0][k]["safe_completed"]]
        clamp_failed=[k for k in passed if not paired_rows[1][k]["safe_completed"]]
        candidates=eligible or clamp_failed or passed or available
        case = old if old in candidates else candidates[0]
        motion=next(b["motion"] for b in cases[case]["spec"]["objects"] if b["name"]==pattern)
        times=motion["times"]
        encounter=[times[int(np.argmax(abs(np.asarray(motion["offsets"])[:,1])))] if pattern=="arc" else times[1],times[-1]]
        records[pattern] = dict(case=case, encounter=encounter, eligible_cases=eligible, historical_case=old,
              selection="Prefer full pass and clamp collision, then full pass and any clamp failure, then full pass, then reference-only. In each category prefer the historical case or the lexical first.",
              full_pass_cases=passed,full_pass_and_clamp_failure_cases=clamp_failed,
              reference_only=case not in eligible, methods={})
        for i,name in enumerate(names):
            preset = resolve_controller(name, MODELS, runtime, True, telemetry=activities, backend="openvino")
            if i<2:
                preset["supplement_trace"] = activities
            path = folder / name / case / "paper_episode.json"
            if not path.exists():
                jobs.append((str(folder), cases[case],name,str(DEFAULT_CHECKPOINT),preset))
    if jobs:
        with ProcessPoolExecutor(max_workers=6) as pool:
            list(pool.map(_run_one,jobs))
    for info in records.values():
        case=info["case"]
        for i,name in enumerate(names):
            row=read(folder/name/case/"paper_episode.json")
            trace=read(Path(row["neural_trace"]))
            if i<2:
                if not trace or not all(all(k in tick for k in activities[-2:]+("upstream_withdrawal",)) for tick in trace):
                    raise ValueError(f"Incomplete 912p mechanism trace for {case}/{name}")
            info["methods"][name] = dict(trajectory=str(Path(row["source"]).relative_to(ROOT.resolve())),
                neural_trace=str(Path(row["neural_trace"]).relative_to(ROOT.resolve())),
                decisions=len(trace), safe_completed=row["safe_completed"], collision=row["collision"], contact_events=row["contact_events"],
                min_clearance_m=row["min_clearance_m"], controller_signals="native neural activity" if i<2 else "planner decision trace")
            if i<2:
                info["methods"][name]["selection_episode_passed"]=paired_rows[i][case]["safe_completed"]
                info["methods"][name]["selection_episode_collision"]=paired_rows[i][case]["collision"]
                info["methods"][name]["telemetry_outcome_reproduced"]=all(
                    row[k]==paired_rows[i][case][k] for k in ("safe_completed","collision","timeout","boundary","fallen"))
    write(ROOT/"t1_mechanism_cases_v2.json", dict(selected=records, historical_selection_available=history.exists()))


def summarize_classical():
    classical = {}
    for m in CLASSICAL:
        rows = [r for s in BLIND for r in load_suite(ROOT/"t1"/f"classical_{s}",s,[m])]
        classical[m]=dict(**detailed(rows),absolute_pass=pass_ci(rows))
    write(ROOT/"t1_classical_blind300.json",dict(layout_seeds=BLIND,methods=classical))


def summarize_phase1():
    summarize_delay()
    summarize_classical()
    ref=load_suite(FROZEN/"eval_dev"/f"layout_{HELD}", HELD, seeded(FULL))
    results={}
    records=[]
    manifest=read(ROOT/"t1/lesions/manifest.json")
    order=sorted(manifest["cases"],key=lambda c:(FAMILIES.index(c["family"]),c["pair"],c["spec"]["name"]))
    draws=np.random.default_rng(101).integers(0,10,(10000,5,10))
    control=ordered_runs(ref,seeded(FULL),order)
    for m in SUPPLEMENT_LESIONS:
        rows=load_suite(ROOT/"t1/lesions",HELD,seeded(m))
        records.extend(rows)
        entry=dict(**detailed(rows),absolute=pass_ci(rows),paired=paired(rows,ref))
        matched=compare(ordered_runs(rows,seeded(m),order),control,draws)
        entry["rss_behavior_audit_paired"]=matched
        entry["paired"].update(diff_pp=matched["delta_pp"],ci95_pp=matched["ci95_pp"],p_empirical=matched["two_sided_p"],
                               clearance_wilcoxon=matched["clearance_wilcoxon"])
        for field in ("family","pattern"):
            reference_groups=buckets(ref,field)
            for k, group in buckets(rows,field).items():
                entry[field][k]["paired"]=paired(group,reference_groups[k])
        results[m]=entry
    write(ROOT/"t1_frozen_lesions_v2.json",dict(layout_seed=HELD,reference=dict(**detailed(ref),absolute=pass_ci(ref)),lesions=results,
          bootstrap_seed=101, bootstrap_draws=10000))
    mechanism(ref,records)
