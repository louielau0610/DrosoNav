"""Execute the preregistered rate capability panel and its user amendments."""
import argparse
import json
from pathlib import Path
import shutil
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
from scipy.sparse import csr_matrix

from history_q1_run import ROOT, Connectome, make_network, write_json, write_csv
from pfl3_discovery_run import OLD_CX, WEIGHTS, load_saved_graph
from capacity_v1_tasks import (PORTS, TASKS, CONDITIONS, calibration_pattern, scenes, perturb,
                               port_means, side_pool, filtered, reference, fit_alarm)


def threshold_record(value, calibration):
    return dict(mode="never" if value == np.inf else "always" if value == -np.inf else "threshold",
                value=float(value) if np.isfinite(value) else None, **calibration)


def make_catalog(conn):
    ports = [np.flatnonzero((conn.types == name.rsplit("_", 1)[0]) &
                           (conn.sides == name.rsplit("_", 1)[1])) for name in PORTS]
    dn = np.array([np.flatnonzero((conn.types == "DNp01") & (conn.sides == side))[0] for side in ("L", "R")])
    keys = sorted(set(zip(conn.types, conn.sides)))
    group = np.array([keys.index((t, s)) for t, s in zip(conn.types, conn.sides)])
    counts = np.bincount(group)
    diagnostic = [j for j, key in enumerate(keys) if key[0] not in ("LC4", "LPLC2")]
    port_groups = [keys.index((name.rsplit("_", 1)[0], name.rsplit("_", 1)[1])) for name in PORTS]
    return dict(ports=ports, input_indices=np.concatenate(ports), port_sizes=[len(p) for p in ports],
                dn=dn, group=group, group_count=counts, diagnostic=np.array(diagnostic),
                port_groups=np.array(port_groups), keys=keys)


def make_model(conn, catalog, config):
    net = make_network(conn, model="rate", matrix_mode="csr", gain=20.0, tau=.05,
                       norm_k=2.0, r_max=80.0, dt=.005)
    if config == "Z":
        net.W.fill(0)
    elif config == "FF":
        block = net.W[np.ix_(catalog["input_indices"], catalog["dn"])].copy()
        net.W.fill(0)
        net.W[np.ix_(catalog["input_indices"], catalog["dn"])] = block
    net._csr = csr_matrix(net.W.T)
    return net


def run_trace(net, normalized, catalog, amplitudes):
    net.reset()
    n = len(normalized)
    dn = np.empty((n, 2), dtype=np.float32)
    units = np.empty((n, 4), dtype=np.float32)
    state = np.empty((n, len(catalog["diagnostic"])), dtype=np.float32)
    amplitude = np.repeat([amplitudes[0], amplitudes[0], amplitudes[1], amplitudes[1]], catalog["port_sizes"])
    external = np.zeros(net.n, dtype=np.float32)
    for j, value in enumerate(normalized):
        external[catalog["input_indices"]] = value * amplitude
        net.step(external)
        pooled = np.bincount(catalog["group"], weights=net.r) / catalog["group_count"]
        dn[j] = net.r[catalog["dn"]]
        units[j] = pooled[catalog["port_groups"]]
        state[j] = pooled[catalog["diagnostic"]]
    assert np.isfinite(dn).all() and np.isfinite(state).all()
    return dict(dn=dn, units=units, state=state)


def normalize(values, calibration):
    scale = np.array(calibration["scale"])
    baseline = np.array(calibration["baseline"])
    return np.divide(values - baseline, scale, out=np.zeros_like(values), where=scale > 1e-8)


def scale_from(zero, full):
    baseline = zero[140:160].mean(axis=0)
    scale = full[140:160].mean(axis=0) - baseline
    return dict(baseline=baseline.tolist(), scale=scale.tolist())


def baseline_traces(x, record, catalog, ztrace):
    ports = port_means(x, catalog["port_sizes"])
    return dict(I=side_pool(ports), U=side_pool(ztrace["units"]),
                F250=side_pool(filtered(ports)), R=reference(ports, record))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    for folder in ("stimuli", "traces/O", "traces/Z", "traces/FF"):
        (out / folder).mkdir(parents=True)
    protocol = dict(plan="docs/malecns_independent_capacity_v1.md", amendment="docs/capacity_v1_amendment.md",
        primary_endpoint="current DNp01 rates; fixed side difference or calibrated single alarm threshold",
        model="rate", matrix="csr", dt_ms=5, tau_ms=50, gain=20, norm_k=2, r_max=80,
        input_amplitude_candidates=[6, 18, 54], tasks=list(TASKS), conditions=list(CONDITIONS),
        configurations=["O", "Z", "FF"], expected_records=2768, expected_holdout_records=2304,
        expected_model_s=3046.4, diagnostic="predefined noninput type-side means; ridge=1; negatives only",
        confidence_floor=.05, prior_research_branches=1360, prior_cue_prefixes=1264,
        created_taipei=datetime.now(ZoneInfo("Asia/Taipei")).isoformat())
    write_json(out / "protocol.json", protocol)
    for name in ("docs/malecns_independent_capacity_v1.md", "docs/capacity_v1_amendment.md",
                 "docs/capacity_v1_literature.md", "analysis/capacity_v1_tasks.py",
                 "analysis/capacity_v1_run.py", "analysis/capacity_v1_analyze.py",
                 "analysis/history_q1_run.py", "analysis/pfl3_discovery_run.py",
                 "neural/network_factory.py", "neural/rate_net.py"):
        dest = out / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    dependencies = ("neural/connectome_net.py", "neural/online_learning.py")
    validation = dict(prior_dependency_sources_equal_current={name:
        (ROOT / name).read_bytes() == (WEIGHTS / "source" / name).read_bytes() for name in dependencies},
        prior_dependency_reference=str((WEIGHTS / "source").relative_to(ROOT)))
    assert all(validation["prior_dependency_sources_equal_current"].values())
    shutil.copyfile(OLD_CX / "graph_O.npz", out / "graph_O.npz")
    conn, expected = load_saved_graph(Connectome(mode="original"), out / "graph_O.npz")
    catalog = make_catalog(conn)
    write_json(out / "catalog.json", dict(port_names=list(PORTS), port_sizes=catalog["port_sizes"],
        input_indices=catalog["input_indices"].tolist(), DNp01_indices=catalog["dn"].tolist(),
        diagnostic_features=[list(catalog["keys"][j]) for j in catalog["diagnostic"]],
        diagnostic_dim=len(catalog["diagnostic"]), input_unit_probe_dim=4))
    models = {name: make_model(conn, catalog, name) for name in ("O", "Z", "FF")}
    assert np.array_equal(models["O"].W, expected)
    assert models["FF"]._csr.nnz == np.count_nonzero(expected[np.ix_(catalog["input_indices"], catalog["dn"])])
    validation.update(original_effective_equal_saved=True, FF_preserved_effective_direct_block=True,
                      Z_nonzero_edges=int(models["Z"]._csr.nnz))
    write_json(out / "validation.json", validation)
    counts = dict(records_completed=0, interface_calibration=0, threshold_calibration=0,
                  diagnostic_calibration=0, holdout=0, model_seconds=0.0, new_rewired_graphs=0, robot_runs=0)

    def event(kind, **fields):
        with (out / "execution_ledger.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event=kind, taipei=datetime.now(ZoneInfo("Asia/Taipei")).isoformat(), **fields)) + "\n")
        write_json(out / "execution_counts.json", counts)

    def simulate(config, record, x, amplitudes):
        event("record_started", config=config, record_id=record["record_id"], split=record["split"])
        trace = run_trace(models[config], x, catalog, amplitudes)
        np.savez_compressed(out / "traces" / config / (record["record_id"] + ".npz"), **trace)
        counts["records_completed"] += 1
        counts[record["split"]] += 1
        counts["model_seconds"] += len(x) * .005
        event("record_completed", config=config, record_id=record["record_id"])
        return trace

    records = []
    def save_input(record, x):
        np.savez_compressed(out / "stimuli" / (record["record_id"] + ".npz"), normalized=x)
        records.append(record)

    # All task arrays and split labels are saved before any neural advance.
    for task in TASKS:
        specifications = [("holdout", 64, 20261101 + TASKS.index(task))]
        if task == "T2": specifications = [("holdout", 64, 20261102)]
        if task == "T3": specifications = [("holdout", 64, 20261103), ("threshold_calibration", 40, 20261031)]
        if task == "T1F": specifications = [("holdout", 64, 20261104)]
        if task != "T3":
            specifications.append(("diagnostic_calibration", 32, 20261020 + ("T1", "T1F", "T2").index(task)))
        for split, count, seed in specifications:
            metadata, profiles = scenes(task, count, seed, split)
            for r, profile in zip(metadata, profiles):
                for condition in CONDITIONS if split == "holdout" else ("clean",):
                    record = dict(r, condition=condition,
                        record_id=f"{task}_{split}_{r['scene']:03d}_{condition}")
                    save_input(record, perturb(profile, record, condition, catalog["port_sizes"]))
    write_json(out / "task_records.json", records)
    event("all_task_inputs_frozen", task_input_arrays=len(records))
    cal_cache, calibration_rows = {}, []
    for stream in range(2):
        for amplitude in (6, 18, 54):
            amplitudes = [0, 0]; amplitudes[stream] = amplitude
            for side in range(2):
                port = 2 * stream + side
                for level in (.25, .5, 1.):
                    key = (stream, amplitude, side, level)
                    record = dict(record_id=f"cal_s{stream}_a{amplitude}_side{side}_v{level}", split="interface_calibration")
                    x = calibration_pattern(catalog["port_sizes"], [port], level)
                    save_input(record, x)
                    trace = simulate("O", record, x, amplitudes)
                    cal_cache[key] = (record, trace)
                    response = float(trace["dn"][140:160, side].mean())
                    calibration_rows.append(dict(stream=("LC4", "LPLC2")[stream], amplitude=amplitude,
                                                 side=("L", "R")[side], level=level, response=response))
    zero_record = dict(record_id="cal_zero", split="interface_calibration")
    zero_x = calibration_pattern(catalog["port_sizes"], [], 0)
    save_input(zero_record, zero_x)
    zero_trace = simulate("O", zero_record, zero_x, [0, 0])
    write_csv(out / "amplitude_calibration.csv", calibration_rows)
    selected, selections = [], []
    for stream, name in enumerate(("LC4", "LPLC2")):
        candidates = []
        for a in (6, 18, 54):
            responses = np.array([[float(cal_cache[stream, a, side, level][1]["dn"][140:160, side].mean())
                                    for level in (.25, .5, 1.)] for side in range(2)])
            spread = float(np.min(responses[:, 2] - responses[:, 0]))
            ok = bool(np.all(responses[:, 1] > .8) and np.all(responses[:, 2] < 72) and spread >= 4)
            candidates.append(dict(amplitude=a, qualifies=ok, min_spread=spread,
                                   below_saturation=bool(np.all(responses[:, 2] < 72))))
        qualified = [c for c in candidates if c["qualifies"]]
        available = [c for c in candidates if c["below_saturation"]]
        choice = qualified[0] if qualified else max(available, key=lambda c:(c["min_spread"], -c["amplitude"])) if available else candidates[0]
        selected.append(choice["amplitude"])
        selections.append(dict(stream=name, selected=choice, candidates=candidates))
    write_json(out / "input_scales.json", dict(amplitudes=selected, streams=selections,
        dynamics_fixed_before_calibration=True, selected_without_task_labels=True))
    event("input_scales_frozen", LC4=selected[0], LPLC2=selected[1])
    print(f"Input scales frozen: LC4={selected[0]}, LPLC2={selected[1]}", flush=True)
    interface_records, o_interfaces = [], {}
    for stream in range(2):
        for side in range(2):
            old, trace = cal_cache[stream, selected[stream], side, 1.]
            interface_records.append(old)
            o_interfaces[old["record_id"]] = trace
    interface_records.append(zero_record); o_interfaces[zero_record["record_id"]] = zero_trace
    for level in (.25, .5, 1.):
        record = dict(record_id=f"cal_all_{level}", split="interface_calibration")
        x = calibration_pattern(catalog["port_sizes"], range(4), level)
        save_input(record, x)
        trace = simulate("O", record, x, selected)
        interface_records.append(record); o_interfaces[record["record_id"]] = trace
    for config in ("Z", "FF"):
        for r in interface_records:
            with np.load(out / "stimuli" / (r["record_id"] + ".npz")) as data:
                simulate(config, r, data["normalized"], selected)
    output_calibration = {}
    for config in ("O", "Z", "FF"):
        with np.load(out / "traces" / config / "cal_zero.npz") as z, np.load(out / "traces" / config / "cal_all_1.0.npz") as f:
            output_calibration[config] = scale_from(z["dn"], f["dn"])
            if config == "Z":
                u_zero, u_full = side_pool(z["units"]), side_pool(f["units"])
                output_calibration["U"] = scale_from(u_zero, u_full)
    z_x, f_x = zero_x, calibration_pattern(catalog["port_sizes"], range(4), 1.)
    for method in ("I", "F250"):
        a, b = [side_pool(port_means(x, catalog["port_sizes"])) for x in (z_x, f_x)]
        if method == "F250": a, b = filtered(a), filtered(b)
        output_calibration[method] = scale_from(a, b)
    write_json(out / "output_calibration.json", output_calibration)
    task_records = [r for r in records if r.get("task")]
    for split in ("threshold_calibration", "diagnostic_calibration"):
        for config in ("O", "Z", "FF"):
            subset = [r for r in task_records if r["split"] == split]
            for r in subset:
                with np.load(out / "stimuli" / (r["record_id"] + ".npz")) as data:
                    simulate(config, r, data["normalized"], selected)
            print(f"Completed {config} {split}: {len(subset)}", flush=True)
    alarm_records = [r for r in task_records if r["split"] == "threshold_calibration"]
    alarm_scores = {name: [] for name in ("O", "Z", "FF", "I", "U", "F250")}
    for r in alarm_records:
        with np.load(out / "stimuli" / (r["record_id"] + ".npz")) as data:
            x = data["normalized"]
        for config in ("O", "Z", "FF"):
            with np.load(out / "traces" / config / (r["record_id"] + ".npz")) as trace:
                alarm_scores[config].append(normalize(trace["dn"], output_calibration[config]).mean(axis=1))
                if config == "Z":
                    for name, values in baseline_traces(x, r, catalog, trace).items():
                        if name != "R": alarm_scores[name].append(normalize(values, output_calibration[name]).mean(axis=1))
    thresholds = {name: threshold_record(*fit_alarm(values, alarm_records)) for name, values in alarm_scores.items()}
    thresholds["R"] = dict(mode="threshold", value=-.3, calibration="analytic task reference")
    write_json(out / "alarm_thresholds.json", thresholds)
    event("alarm_thresholds_frozen")
    holdout = [r for r in task_records if r["split"] == "holdout"]
    for config in ("O", "Z", "FF"):
        for j, r in enumerate(holdout, 1):
            with np.load(out / "stimuli" / (r["record_id"] + ".npz")) as data:
                simulate(config, r, data["normalized"], selected)
            if j % 192 == 0:
                print(f"Holdout {config}: {j}/{len(holdout)}", flush=True)
    write_json(out / "records.json", records)
    assert counts["records_completed"] == 2768 and counts["holdout"] == 2304
    write_json(out / "run_status.json", dict(status="simulation_complete", counts=counts,
        elapsed_wall_s=time.perf_counter() - started))
    event("simulation_complete")
    print(f"All {counts['records_completed']} network records completed.", flush=True)


if __name__ == "__main__":
    main()
