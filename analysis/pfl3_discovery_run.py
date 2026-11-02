"""Record PFL3 on the three saved CX-W graphs under the frozen direction protocol."""
import argparse
import copy
import csv
import json
from datetime import datetime
from pathlib import Path
import shutil
import time
from zoneinfo import ZoneInfo

import numpy as np

from history_q1_run import ROOT, STATES, Connectome, make_network, branch, advance, write_csv, write_json
from output_feasibility_recording import InternalRecorder

REFERENCE = ROOT / "results/malecns_history_v1/output_feasibility_20261027_01"
WEIGHTS = ROOT / "results/malecns_history_v1/q2_cx_weight_20261027_01"
OLD_CX = ROOT / "results/malecns_history_v1/q2_cx_20261026_02"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_saved_graph(original, path):
    """Reconstruct saved raw graph and its effective weights without making a new graph."""
    with np.load(path) as graph:
        for name, value in (("body_id", original.body_ids), ("type", original.types),
                            ("side", original.sides), ("sign", original.sign)):
            assert np.array_equal(graph[name], value), (path.name, name)
        pre, post = graph["pre"], graph["post"]
        conn = copy.copy(original)
        conn.syn = np.zeros_like(original.syn)
        conn.syn[pre, post] = graph["raw_count"]
        conn.W = conn.syn * conn.sign[:, None]
        denominator = np.abs(conn.W).sum(axis=0)
        conn.W_rel = (conn.W / np.maximum(denominator, 1e-6)[None, :]).astype(np.float32)
        expected = np.zeros((conn.n, conn.n), dtype=np.float64)
        expected[pre, post] = graph["effective_weight"]
    return conn, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    protocol = dict(plan="docs/pfl3_function_discovery_plan.md", created_taipei=datetime.now(ZoneInfo("Asia/Taipei")).isoformat(),
        original_reference=str(REFERENCE.relative_to(ROOT)), graph_reference=str(WEIGHTS.relative_to(ROOT)),
        configurations=["O", "W1", "W2", "W3"], reused_O=48, planned_new_branches=144,
        planned_warmups=3, new_graphs=0, model="lif", matrix="csr", engine="cpp", gain=20.0,
        norm_k=2.0, bg_noise=0.0, internal_dt_ms=1, stage_ms=50, cue_ms=[400, 400], delay_ms=3000,
        observed="PFL3 spikes at every internal update", graph_seeds=[3101, 3102, 3103],
        windows_ms=[[100, 300], [800, 1000], [2800, 3000]], boundary="left open, right closed",
        timing_bin_ms=10, history_features="per-cell bin count minus per-cell window count / 20",
        targets="plus_minus=-1, minus_plus=+1", split="existing fit/holdout; exploratory, not independent confirmation",
        ridge="mean squared error + sum of squared weights; unpenalized intercept; train means only; no scaling",
        temporal_distance_tau_ms=[1, 10, 50], temporal_distance_tail="five time constants, 1ms steps",
        jitter_ms=[1, 5, 10], jitter_replicates=10, jitter_boundary="reflection, preserve coincident-event multiplicity",
        surrogate_modes=["full_200ms", "within_50ms"], surrogate_replicates=10,
        baseline="six fixed EPG phase bins x four independent leak time constants: 20, 50, 120, 300 ms",
        random_seed_base=20261027, seed_table_dimensions=[5, 10, 48, 24],
        planned_main_fits=24, planned_surrogate_fits=80, planned_baseline_fits=3, robot_runs=0)
    write_json(out / "protocol.json", protocol)
    for relative in ("docs/pfl3_function_discovery_plan.md", "analysis/pfl3_discovery_run.py",
                     "analysis/pfl3_discovery_analyze.py", "analysis/output_feasibility_recording.py",
                     "analysis/history_q1_run.py", "neural/lif_kernel.cc", "neural/lif_backend.py",
                     "neural/lif_cpp.py", "neural/network_factory.py", "neural/circuit_io.py"):
        target = out / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    for name in ("inputs.npz", "catalog.json", "nodes.csv", "input_mapping.csv"):
        shutil.copyfile(REFERENCE / name, out / name)
    shutil.copyfile(REFERENCE / "branches.csv", out / "reference_O_branches.csv")
    shutil.copyfile(REFERENCE / "recording_lif_kernel.so", out / "recording_lif_kernel.so")
    shutil.copyfile(WEIGHTS / "graph_checks.json", out / "prior_graph_checks.json")
    for name in ("W1", "W2", "W3"):
        shutil.copyfile(WEIGHTS / f"graph_{name}.npz", out / f"graph_{name}.npz")
    seeds = (protocol["random_seed_base"] + np.arange(5 * 10 * 48 * 24, dtype=np.uint32)).reshape(5, 10, 48, 24)
    np.savez_compressed(out / "seed_table.npz", seeds=seeds,
        kinds=np.array(["jitter_1", "jitter_5", "jitter_10", "full_200ms", "within_50ms"]))
    counts = dict(warmups_started=0, warmups_completed=0, branches_started=0, branches_completed=0,
                  cue_prefixes_completed=0, reused_O=48, new_graphs=0, robot_runs=0)

    def event(kind, **fields):
        with (out / "execution_ledger.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event=kind, taipei=datetime.now(ZoneInfo("Asia/Taipei")).isoformat(),
                                         **fields), ensure_ascii=False) + "\n")
        write_json(out / "execution_counts.json", counts)

    original = Connectome(mode="original")
    catalog = json.loads((out / "catalog.json").read_text(encoding="utf-8"))
    observed = np.asarray(catalog["indices"])[catalog["groups"]["PFL3"]]
    assert len(observed) == 24 and np.array_equal(observed, original.of_type("PFL3"))
    records = read_csv(out / "reference_O_branches.csv")
    assert len(records) == 48
    with np.load(out / "inputs.npz") as data:
        cues = data["cue_external"].copy()
        cue_currents = data["cue_current"].copy()
        background = data["delay_external"].copy()
    with np.load(OLD_CX / "cue_inputs.npz") as data:
        assert np.array_equal(cues, data["external"]) and np.array_equal(cue_currents, data["transformed"])
    with np.load(OLD_CX / "delay_inputs.npz") as data:
        assert np.array_equal(background[0], data["stage1"]) and np.array_equal(background[1], data["stage2"])
    validation = dict(frozen_input_and_transformed_currents_match_previous=True,
                      PFL3_indices_match_original=True, prior_recording_library_reused=True,
                      graph_checks_reused="prior_graph_checks.json", graph_effective_matrix_matches={})
    recorder = InternalRecorder(out / "recording_lif_kernel.so", observed)
    rows = []
    try:
        for name in ("W1", "W2", "W3"):
            conn, expected = load_saved_graph(original, out / f"graph_{name}.npz")
            base = make_network(conn, model="lif", matrix_mode="csr", lif_engine="cpp",
                                gain=20.0, norm_k=2.0, bg_noise=0.0)
            assert np.array_equal(base.W, expected)
            validation["graph_effective_matrix_matches"][name] = True
            write_json(out / "validation.json", validation)
            counts["warmups_started"] += 1
            event("warmup_started", config=name)
            for _ in range(20):
                advance(base, background)
            counts["warmups_completed"] += 1
            event("warmup_completed", config=name, model_s=2.0)
            target = out / "traces" / name
            target.mkdir(parents=True)
            for record in records:
                source_id = record["branch_id"]
                net = branch(base)
                if source_id == "B001":
                    assert all(not np.shares_memory(getattr(net, k), getattr(base, k)) for k in STATES)
                    assert net.rate is net.r
                meta = dict(record, config=name, branch_origin="new_instrumented_replay", original_branch_id=source_id)
                condition = int(record["input_index"])
                order = (0, 1) if record["history"] == "plus_minus" else (1, 0)
                counts["branches_started"] += 1
                event("branch_started", config=name, branch_id=source_id)
                chunks = []
                for sign_index in order:
                    for _ in range(4):
                        for external in cues[condition, sign_index]:
                            chunks.append(recorder.step(net, external)[:, :, 3].astype(np.uint8))
                counts["cue_prefixes_completed"] += 1
                for _ in range(30):
                    for external in background:
                        chunks.append(recorder.step(net, external)[:, :, 3].astype(np.uint8))
                spikes = np.concatenate(chunks)
                assert spikes.shape == (3800, 24)
                np.savez_compressed(target / f"{source_id}.npz", s=spikes, indices=observed,
                                    tick=np.arange(1, 3801, dtype=np.int32))
                rows.append(meta)
                counts["branches_completed"] += 1
                write_csv(out / "branches.csv", rows)
                event("branch_completed", config=name, branch_id=source_id, model_s=3.8)
                if counts["branches_completed"] % 12 == 0:
                    print(f"{counts['branches_completed']}/144 recorded ({name}, {source_id})", flush=True)
    except Exception as exc:
        event("execution_failed", error_type=type(exc).__name__, error=str(exc))
        write_json(out / "run_status.json", dict(status="execution_failure", counts=counts))
        raise
    assert counts["branches_completed"] == 144 and counts["warmups_completed"] == 3
    duration = time.perf_counter() - started
    write_json(out / "run_status.json", dict(status="simulation_complete", elapsed_wall_s=duration, counts=counts))
    (out / "execution.md").write_text(
        "# 执行记录\n\n"
        f"开始：{protocol['created_taipei']}；运行与保存耗时 {duration:.2f} 秒。\n\n"
        "Original 的 48 条完整轨迹只读复用。W1/W2/W3 使用已保存图，各做一次 2 s 预运行和 48 条历史，"
        "共新增 144 条、553.2 模型秒。记录已有已验证内核的 24 个 PFL3 每 1 ms 脉冲；"
        "无新增重连、网络参数调整或机器人运行。旧 W 运行与本批重放并非独立样本。\n",
        encoding="utf-8")
    print(f"Completed 144 W histories; elapsed {duration:.2f} s.", flush=True)


if __name__ == "__main__":
    main()
