"""Run the frozen 64-branch PFN input-alignment pilot; no graph rewiring."""
import argparse
import json
from datetime import datetime
from pathlib import Path
import shutil
import time
from zoneinfo import ZoneInfo

import numpy as np

from history_q1_run import ROOT, STATES, Connectome, make_network, branch, advance, write_csv, write_json
from pfl3_discovery_run import REFERENCE, WEIGHTS, OLD_CX, load_saved_graph, read_csv
from output_feasibility_recording import InternalRecorder
from pfn_alignment_analyze import centered

DESIGN = ROOT / "results/malecns_history_v1/structure_design_20261027_01"
PORTS = ("PFNd_L", "PFNd_R", "PFNv_L", "PFNv_R")
MAPS = ("A0", "P1", "P2", "P3")


def prepare_inputs(conn, net, out):
    """Save all inputs, within-port permutations and templates before any advance."""
    rows = read_csv(DESIGN / "PFN_coordinates.csv")
    sources = [np.array([int(r["index"]) for r in rows if r["type"] + "_" + r["PB_side"] == g])
               for g in PORTS]
    phases = [np.array([float(r["test_coordinate_rad"]) for r in rows
                        if r["type"] + "_" + r["PB_side"] == g]) for g in PORTS]
    assert [len(s) for s in sources] == [20, 20, 10, 10]
    for r in rows:
        assert int(conn.body_ids[int(r["index"])] ) == int(r["body_id"])
    hdb = conn.of_type("hDeltaB")
    assert len(hdb) == 19
    with np.load(REFERENCE / "inputs.npz") as data:
        background = data["delay_external"].astype(np.float64)
    assert not np.any(background[0])
    assert not np.any(background[:, np.flatnonzero(conn.types != "PFL3")])
    permutations = [[np.arange(len(s)) for s in sources]]
    for seed in (20261028, 20261029, 20261030):
        rng = np.random.default_rng(seed)
        permutations.append([rng.permutation(len(s)) for s in sources])
    permutation_rows, records, external = [], [], []
    templates = np.zeros((4, 4, len(hdb)), dtype=np.float64)
    for m, name in enumerate(MAPS):
        for g, port in enumerate(PORTS):
            for destination, origin in enumerate(permutations[m][g]):
                permutation_rows.append(dict(mapping=name, port=port,
                    destination_index=int(sources[g][destination]),
                    profile_source_index=int(sources[g][origin])))
            for k, degrees in enumerate((0, 90, 180, 270)):
                profile = 60.0 * np.maximum(np.cos(phases[g] - np.deg2rad(degrees)), 0.0)
                stages = background.copy()
                stages[:, sources[g]] += profile[permutations[m][g]]
                if m == 0:
                    x = net._ext_current(stages[0])[sources[g]]
                    templates[g, k] = x @ net.W[np.ix_(sources[g], hdb)]
                else:
                    reference = external[g * 4 + k]
                    assert np.array_equal(np.sort(stages[:, sources[g]], axis=1),
                                          np.sort(reference[:, sources[g]], axis=1))
                    assert np.array_equal(np.sort(net._ext_current(stages[0])[sources[g]]),
                                          np.sort(net._ext_current(reference[0])[sources[g]]))
                records.append(dict(branch_id=f"B{len(records)+1:03d}", input_index=len(records),
                                    mapping=name, port=port, port_index=g, phase_index=k,
                                    profile_phase_deg=degrees))
                external.append(stages)
    norms = [float(np.linalg.norm(centered(t))) for t in templates]
    write_csv(out / "permutations.csv", permutation_rows)
    write_csv(out / "conditions.csv", records)
    values = np.array(external)
    currents = np.array([[net._ext_current(s) for s in pair] for pair in values])
    np.savez_compressed(out / "inputs.npz", external=values, current=currents,
                        background=background, templates=templates, hDeltaB_indices=hdb,
                        **{port + "_indices": s for port, s in zip(PORTS, sources)})
    write_json(out / "input_validation.json", dict(port_sizes=[len(s) for s in sources],
        templates_centered_norm=norms, input_and_current_multisets_preserved=True,
        source_cells_match_design=True, background_only_PFL3=True,
        coordinate_scope="PB-label test coordinates, not physiological heading calibration"))
    assert all(n > 0 for n in norms), "Pre-advance stop: an anatomical template is unidentifiable"
    return records, values, background, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    protocol = dict(plan="docs/structure_first_experiment_plan.md", ports=list(PORTS),
        mappings=list(MAPS), permutation_seeds=[20261028, 20261029, 20261030],
        permutation_rng="numpy default_rng, each seed consumes ports in listed order",
        graph="saved Original", graph_reference=str((OLD_CX / "graph_O.npz").relative_to(ROOT)),
        model="lif", matrix="csr", engine="cpp", gain=20.0, norm_k=2.0, bg_noise=0.0,
        internal_dt_ms=1, outer_dt_ms=5, stage_ms=50, cue_ms=400, warmup_ms=2000,
        profile_phase_deg=[0, 90, 180, 270], input_peak=60.0,
        input="60*max(cos(PB-label coordinate - profile phase),0), one port per trial",
        primary_window_ms=[200, 400], primary="DeltaK: mean across four ports of A0 K minus mean P K",
        template="A0 transformed external current projected by saved effective PFN-hDeltaB weights",
        centering="remove row and column means, add grand mean on 4x19 matrices",
        zero_response="K=0, explicitly no spatial response", zero_template="stop before warmup",
        auxiliary_anchor_ms=[50, 200, 400], auxiliary_channels=["v", "I", "a"],
        planned_branches=64, planned_warmups=1, planned_model_s=27.6, probe_fits=0,
        new_graphs=0, robot_runs=0, BLAS_threads=1,
        created_taipei=datetime.now(ZoneInfo("Asia/Taipei")).isoformat())
    write_json(out / "protocol.json", protocol)
    for relative in ("docs/structure_first_experiment_plan.md", "analysis/pfn_alignment_run.py",
                     "analysis/pfn_alignment_analyze.py", "analysis/history_q1_run.py",
                     "analysis/pfl3_discovery_run.py", "analysis/output_feasibility_recording.py",
                     "neural/lif_backend.py", "neural/lif_cpp.py", "neural/lif_kernel.cc",
                     "neural/network_factory.py", "neural/circuit_io.py"):
        dest = out / "source" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, dest)
    dependencies = ("neural/connectome_net.py", "neural/rate_net.py", "neural/online_learning.py")
    validation = dict(prior_dependency_sources_equal_current={name:
        (ROOT / name).read_bytes() == (WEIGHTS / "source" / name).read_bytes() for name in dependencies},
        prior_dependency_reference=str((WEIGHTS / "source").relative_to(ROOT)))
    assert all(validation["prior_dependency_sources_equal_current"].values())
    shutil.copyfile(REFERENCE / "recording_lif_kernel.so", out / "recording_lif_kernel.so")
    shutil.copyfile(OLD_CX / "graph_O.npz", out / "graph_O.npz")
    for name in ("PFN_coordinates.csv", "hDeltaB_coordinates.csv"):
        shutil.copyfile(DESIGN / name, out / name)
    original = Connectome(mode="original")
    conn, expected = load_saved_graph(original, out / "graph_O.npz")
    base = make_network(conn, model="lif", matrix_mode="csr", lif_engine="cpp",
                        gain=20.0, norm_k=2.0, bg_noise=0.0)
    validation["effective_graph_equal_saved"] = bool(np.array_equal(base.W, expected))
    assert validation["effective_graph_equal_saved"]
    records, external, background, sources = prepare_inputs(conn, base, out)
    groups = {port: s for port, s in zip(PORTS, sources)}
    groups.update({t: conn.of_type(t) for t in ("hDeltaB", "hDeltaA", "hDeltaI", "hDeltaM", "PFL3")})
    observed = np.sort(np.concatenate(list(groups.values())))
    write_json(out / "catalog.json", dict(indices=observed.tolist(),
        groups={name: np.flatnonzero(np.isin(observed, s)).tolist() for name, s in groups.items()},
        time="tick 1 is 1 ms after PFN cue onset", auxiliary_anchor_ms=protocol["auxiliary_anchor_ms"],
        auxiliary_channels=protocol["auxiliary_channels"]))
    write_csv(out / "nodes.csv", [dict(column=j, index=int(i), body_id=int(conn.body_ids[i]),
        type=str(conn.types[i]), soma_side=str(conn.sides[i])) for j, i in enumerate(observed)])
    write_json(out / "validation.json", validation)
    counts = dict(warmups_started=0, warmups_completed=0, branches_started=0,
                  branches_completed=0, cue_prefixes_completed=0, new_graphs=0, probe_fits=0, robot_runs=0)

    def event(kind, **fields):
        with (out / "execution_ledger.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event=kind,
                taipei=datetime.now(ZoneInfo("Asia/Taipei")).isoformat(), **fields)) + "\n")
        write_json(out / "execution_counts.json", counts)

    (out / "traces").mkdir()
    recorder = InternalRecorder(out / "recording_lif_kernel.so", observed)
    completed = []
    try:
        counts["warmups_started"] += 1
        event("warmup_started")
        for _ in range(20):
            advance(base, background)
        counts["warmups_completed"] += 1
        np.savez_compressed(out / "warmup_state.npz", **{name: getattr(base, name) for name in STATES})
        event("warmup_completed", model_s=2.0)
        for r in records:
            net = branch(base)
            if not completed:
                assert all(not np.shares_memory(getattr(net, k), getattr(base, k)) for k in STATES)
            counts["branches_started"] += 1
            event("branch_started", **r)
            spikes, auxiliary = [], []
            for stage in range(8):
                values = recorder.step(net, external[r["input_index"], stage % 2])
                spikes.append(values[:, :, 3].astype(np.uint8))
                if (stage + 1) * 50 in protocol["auxiliary_anchor_ms"]:
                    auxiliary.append(values[-1, :, :3])
            s = np.concatenate(spikes)
            assert s.shape == (400, len(observed))
            np.savez_compressed(out / "traces" / (r["branch_id"] + ".npz"), s=s,
                                auxiliary=np.stack(auxiliary), tick=np.arange(1, 401, dtype=np.int32))
            counts["branches_completed"] += 1
            counts["cue_prefixes_completed"] += 1
            completed.append(r)
            write_csv(out / "branches.csv", completed)
            event("branch_completed", branch_id=r["branch_id"], model_s=0.4)
            if len(completed) % 16 == 0:
                print(f"{len(completed)}/64 complete: {r['mapping']}", flush=True)
    except Exception as exc:
        event("execution_failed", error_type=type(exc).__name__, error=str(exc))
        write_json(out / "run_status.json", dict(status="execution_failure", counts=counts))
        raise
    assert counts["branches_completed"] == 64 and counts["warmups_completed"] == 1
    elapsed = time.perf_counter() - started
    write_json(out / "run_status.json", dict(status="simulation_complete", counts=counts, elapsed_wall_s=elapsed))
    (out / "execution.md").write_text(
        f"# 执行记录\n\n开始：{protocol['created_taipei']}。运行及保存耗时 {elapsed:.2f} 秒，分析另计。\n\n"
        "64 条新分支、一次 2 秒共享预运行，共 27.6 模型秒。无新图、拟合读出或机器人。"
        "先保存协议、排列、输入、电流与模板，再推进模型。复用既有逐步记录内核；有效矩阵与保存 Original 一致。"
        "旧依赖源码按字节一致，来源记录于 validation.json。使用 WSL root 和单线程 BLAS/OMP。\n",
        encoding="utf-8")
    print(f"Completed 64 branches; elapsed {elapsed:.2f} s.", flush=True)


if __name__ == "__main__":
    main()
