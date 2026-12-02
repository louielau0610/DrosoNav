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


def historical_examples():
    original = Path("runs/paper_v3/figures/mechanism_cases.json")
    if original.is_file():
        return read(original)["selected"], str(original)
    receipt = ROOT/"t1_historical_mechanism_cases.json"
    if receipt.is_file():
        return read(receipt)["selected"], str(receipt)
    from xml.etree import ElementTree
    from subprocess import check_output
    pdf = next((parent/"paper_rss/figures/fig_mechanism_symmetry_and_yield.pdf"
                for parent in Path.cwd().parents
                if (parent/"paper_rss/figures/fig_mechanism_symmetry_and_yield.pdf").is_file()), None)
    if pdf is None:
        return {}, None
    svg = ElementTree.fromstring(check_output(["pdftocairo","-svg",str(pdf),"-"]))
    words = ElementTree.fromstring(check_output(["pdftotext","-bbox",str(pdf),"-"]))
    centers = []
    for path in svg.iter():
        style = path.get("style","")
        points = path.get("d","").split()
        if ("fill:rgb(16.470337%,37.254333%,63.136292%)" in style and "stroke-width:1;" in style
                and points[::3] == ["M","L","M","L"]):
            centers.append((float(points[1])+float(points[4]))/2)
    ticks = {w.text:(float(w.get("xMin"))+float(w.get("xMax")))/2 for w in words.iter()
             if w.tag.endswith("word") and abs(float(w.get("yMin"))-416.53)<0.05}
    if len(centers)!=2:
        raise ValueError("The archival figure has unexpected MPPI contact markers")
    summary=Path("runs/paper_v3/heldout100/benchmark_summary.json")
    episodes=read(summary)["episodes"]
    selected={}
    for pattern, center, (left,right) in zip(("arc","rear"),sorted(centers),(("2","3"),("0.5","1.0"))):
        time=float(left)+(center-ticks[left])*(float(right)-float(left))/(ticks[right]-ticks[left])
        candidates={}
        for row in episodes:
            if row["preset"]!=CLASSICAL[0] or row["pattern"]!=pattern or not row["collision"]:
                continue
            candidates[row["case"]]=row["contact_events"][0]["geometry_time_s"]
        matched=[case for case,t in candidates.items() if abs(time-t)<0.001]
        if len(matched)!=1:
            raise ValueError(f"Ambiguous archival figure case for {pattern}: {matched}")
        selected[pattern]=dict(case=matched[0],planner_contact_time_from_figure_s=time,
             archived_first_contact_s=candidates[matched[0]],all_candidate_contact_times_s=candidates,
             contact_marker_center_pdf_points=center,axis_tick_centers_pdf_points={t:ticks[t] for t in (left,right)})
    write(receipt,dict(source_figure=str(pdf),source_summary=str(summary),selected=selected,
          matching="MPPI blue contact marker against the first archived planner collision in each subplot, unique within one millisecond."))
    return selected,str(receipt)


def mechanism(full, lesions):
    folder = (ROOT / "t1" / "mechanism").resolve()
    runtime = folder / "runtime"
    runtime.mkdir(exist_ok=True, parents=True)
    prior, history = historical_examples()
    names = [f"{FULL}_s101","v2_global_clamp_s101", CLASSICAL[0]]
    cases = {c["spec"]["name"]: c for c in read((ROOT/"t1/lesions/manifest.json"))["cases"]}
    paired_rows = [{r["case"]:r for r in group if r["preset"]==name}
                   for group,name in zip((full,lesions),names)]
    records = {}
    activities = (*CORE_ACTIVITY,"yield_retreat","yield_turn")
    presets = {}
    for i,name in enumerate(names):
        preset = resolve_controller(name, MODELS, runtime, True, telemetry=activities, backend="openvino")
        if i<2:
            preset["supplement_trace"] = activities
        presets[name]=preset

    def replay(selected):
        jobs=[(str(folder),cases[case],name,str(DEFAULT_CHECKPOINT),presets[name])
              for case in sorted(set(selected)) for name in names
              if not (folder/name/case/"paper_episode.json").exists()]
        if jobs:
            with ProcessPoolExecutor(max_workers=6) as pool:
                list(pool.map(_run_one,jobs))

    def window(case,pattern):
        motion=next(b["motion"] for b in cases[case]["spec"]["objects"] if b["name"]==pattern)
        times=motion["times"]
        start=times[int(np.argmax(abs(np.asarray(motion["offsets"])[:,1])))] if pattern=="arc" else times[1]
        return [start,times[-1]]

    replay([info["case"] for info in prior.values() if info["case"] in cases])
    for pattern in ("arc", "rear"):
        available = sorted(k for k,c in cases.items() if c["spec"]["pattern"]==pattern)
        eligible = [k for k in available if paired_rows[0][k]["safe_completed"] and paired_rows[1][k]["collision"]]
        old = prior.get(pattern, {}).get("case")
        passed=[k for k in available if paired_rows[0][k]["safe_completed"]]
        clamp_failed=[k for k in passed if not paired_rows[1][k]["safe_completed"]]
        diagnostic={}
        typical=False
        if old in available:
            old_rows=[read(folder/name/old/"paper_episode.json") for name in names]
            diagnostic={name:{k:row[k] for k in ("safe_completed","collision","min_clearance_m","contact_events")}
                        for name,row in zip(names,old_rows)}
            contrast=old_rows[2 if pattern=="arc" else 1]
            start=window(old,pattern)[0] if pattern=="arc" else 0.
            typical=bool(old in passed and old_rows[0]["safe_completed"] and contrast["collision"] and
                         any(pattern in e["pair"] and e["geometry_time_s"]>=start for e in contrast["contact_events"]))
        case = old if typical else (eligible or clamp_failed or passed or available)[0]
        records[pattern] = dict(case=case, encounter=window(case,pattern), eligible_cases=eligible, historical_case=old,
              selection="Prefer historical full pass with MPPI collision on the returning arc or clamp rear collision. Otherwise use the lexical first full pass and clamp collision, full pass and any clamp failure, full pass, or reference layout in that order.",
              historical_contrast_reproduced=typical,historical_replay=diagnostic,
              full_pass_cases=passed,full_pass_and_clamp_failure_cases=clamp_failed,
              reference_only=not typical and case not in eligible, methods={})
    replay([entry["case"] for entry in records.values()])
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
    write(ROOT/"t1_mechanism_cases_v2.json", dict(selected=records, historical_selection_available=bool(prior),historical_selection_source=history))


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
