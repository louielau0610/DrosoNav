"""Frozen AAX/ABX/BAX/BBX experiment: four saved graphs, 384 new histories."""
import argparse
import json
from datetime import datetime
from pathlib import Path
import shutil
import time
from zoneinfo import ZoneInfo

import numpy as np

from history_q1_run import ROOT, STATES, Connectome, CircuitIO, make_network, branch, advance, write_csv, write_json
from history_q2_cx_run import CORE_TYPES, direction_inputs
from pfl3_discovery_run import REFERENCE, WEIGHTS, OLD_CX, read_csv, load_saved_graph
from output_feasibility_recording import InternalRecorder
from same_different_analyze import build_baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    protocol = dict(plan="docs/same_different_discovery_plan.md",
        created_taipei=datetime.now(ZoneInfo("Asia/Taipei")).isoformat(),
        configurations=["O", "W1", "W2", "W3"], sequences=["AAX", "ABX", "BAX", "BBX"],
        labels=[1, -1, -1, 1], model="lif", matrix="csr", engine="cpp", gain=20.0,
        norm_k=2.0, bg_noise=0.0, internal_dt_ms=1, outer_dt_ms=5, stage_ms=50,
        warmup_ms=2000, cue_ms=[400, 400, 200], delay_ms=1000,
        common_X=dict(heading_deg=0, amplitude=1.0), fit_theta=[40, 50, 60, 70, 80, 90],
        test_theta=[45, 55, 65, 75, 85, 95], amplitudes=[0.6, 1.0],
        histories_per_graph=96, planned_branches=384, planned_warmups=4,
        new_graphs=0, reused_histories=0, robot_runs=0, planned_model_s=776,
        windows_ms=[[100, 300], [800, 1000]], timing_bin_ms=10,
        primary="test G on raw 24-cell x 20-bin PFL3 counts at (0.1,0.3]s after X",
        ridge="mean squared loss + squared weights; unpenalized intercept; fit means only",
        main_fits=16, baseline_fits=4, jitter_ms=[1, 5, 10], jitter_replicates=10,
        jitter_seed_base=20261027, auxiliary_anchor_ms=[800, 1000, 1300, 2000],
        auxiliary_groups=["E", "H", "PFL3"], auxiliary_channels=["v", "I", "a"],
        baseline_tau_ms=[20, 50, 120, 300], baseline_groups=6,
        baseline_Q="square each sampled L state before centering; no feedback",
        numerical_additivity_check_atol=1e-12, BLAS_threads=1,
        input_reference=str(REFERENCE.relative_to(ROOT)), graph_reference=str(WEIGHTS.relative_to(ROOT)),
        dependency_reference=str((WEIGHTS / "source").relative_to(ROOT)))
    write_json(out / "protocol.json", protocol)
    for relative in ("docs/same_different_discovery_plan.md", "analysis/same_different_run.py",
                     "analysis/same_different_analyze.py", "analysis/pfl3_discovery_run.py",
                     "analysis/pfl3_discovery_analyze.py", "analysis/history_q1_run.py",
                     "analysis/history_q2_cx_run.py", "analysis/history_q1_analyze.py",
                     "analysis/output_feasibility_recording.py", "neural/lif_backend.py",
                     "neural/lif_cpp.py", "neural/lif_kernel.cc", "neural/network_factory.py",
                     "neural/circuit_io.py"):
        dest = out / "source" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, dest)
    dependencies = ("neural/connectome_net.py", "neural/rate_net.py", "neural/online_learning.py")
    validation = {"prior_dependency_sources_equal_current": {
        name: (ROOT / name).read_bytes() == (WEIGHTS / "source" / name).read_bytes() for name in dependencies}}
    assert all(validation["prior_dependency_sources_equal_current"].values())
    shutil.copyfile(REFERENCE / "recording_lif_kernel.so", out / "recording_lif_kernel.so")
    shutil.copyfile(REFERENCE / "input_mapping.csv", out / "input_mapping.csv")
    shutil.copyfile(WEIGHTS / "graph_checks.json", out / "prior_graph_checks.json")
    for config in protocol["configurations"]:
        shutil.copyfile(WEIGHTS / f"graph_{config}.npz", out / f"graph_{config}.npz")

    original = Connectome(mode="original")
    io = CircuitIO(original)
    with np.load(REFERENCE / "inputs.npz") as data:
        cues, background = data["cue_external"].copy(), data["delay_external"].copy()
        old_currents = data["cue_current"].copy()
    with np.load(OLD_CX / "cue_inputs.npz") as saved:
        assert np.array_equal(cues, saved["external"]) and np.array_equal(old_currents, saved["transformed"])
    common = np.array(direction_inputs(io, 0.0, 1.0))
    assert np.array_equal(common[1] - common[0], background[1])
    assert not np.any(background[:, io.epg]) and not np.any(background[0])
    current_net = make_network(original, model="lif", matrix_mode="csr", lif_engine="cpp",
                               gain=20.0, norm_k=2.0, bg_noise=0.0)
    assert np.array_equal(np.array([[[current_net._ext_current(s) for s in pair]
                                    for pair in condition] for condition in cues]), old_currents)
    np.savez_compressed(out / "inputs.npz", cue_external=cues, cue_current=old_currents,
        X_external=common, X_current=np.array([current_net._ext_current(s) for s in common]),
        delay_external=background, delay_current=np.array([current_net._ext_current(s) for s in background]))
    conditions = read_csv(REFERENCE / "input_conditions.csv")
    records = []
    for index, condition in enumerate(conditions):
        for sequence, label, c1, c2 in (("AAX", 1, 0, 0), ("ABX", -1, 0, 1),
                                       ("BAX", -1, 1, 0), ("BBX", 1, 1, 1)):
            records.append(dict(branch_id=f"B{len(records)+1:03d}", quartet_id=f"C{index+1:02d}",
                input_index=index, split=condition["split"], theta_deg=condition["theta_deg"],
                amplitude=condition["amplitude"], sequence=sequence, cue1=c1, cue2=c2, label=label))
    assert len(records) == 96
    for offset in range(0, 96, 4):
        quartet = records[offset:offset+4]
        for position in ("cue1", "cue2"):
            assert all(sum(r["label"] for r in quartet if r[position] == v) == 0 for v in (0, 1))
    write_csv(out / "conditions.csv", records)
    seed_table = (20261027 + np.arange(3 * 10 * 96 * 24, dtype=np.uint32)).reshape(3, 10, 96, 24)
    np.savez_compressed(out / "seed_table.npz", seeds=seed_table, delta_ms=np.array([1, 5, 10]))
    core = original.of_type(*CORE_TYPES)
    groups = dict(E=io.epg, H=core[original.types[core] != "EPG"], PFL3=io.pfl3)
    auxiliary_indices = np.sort(np.concatenate(list(groups.values())))
    catalog = dict(pfl3_indices=io.pfl3.tolist(), auxiliary_indices=auxiliary_indices.tolist(),
        auxiliary_groups={name: np.flatnonzero(np.isin(auxiliary_indices, indices)).tolist()
                          for name, indices in groups.items()}, auxiliary_channels=["v", "I", "a"],
        auxiliary_anchor_ms=protocol["auxiliary_anchor_ms"], X_end_ms=1000,
        time="tick 1 is 1ms after cue1 onset; delay_ms=tick-1000")
    write_json(out / "catalog.json", catalog)
    write_csv(out / "nodes.csv", [dict(index=int(i), body_id=int(original.body_ids[i]),
        type=str(original.types[i]), side=str(original.sides[i]),
        group=next(name for name, indices in groups.items() if i in indices)) for i in auxiliary_indices])

    linear = build_baseline(out, records)
    residual = linear[0::4] + linear[3::4] - linear[1::4] - linear[2::4]
    validation.update(labels_balanced_at_both_positions=True, common_X_and_delay_shared=True,
        A_B_vectors_and_currents_equal_frozen=True, baseline_additivity_max_abs=float(np.max(np.abs(residual))),
        effective_graphs_equal_saved={})
    assert np.allclose(residual, 0.0, rtol=0, atol=protocol["numerical_additivity_check_atol"])
    write_json(out / "validation.json", validation)
    del linear, residual
    counts = dict(warmups_started=0, warmups_completed=0, branches_started=0, branches_completed=0,
                  cue_prefixes_completed=0, new_graphs=0, robot_runs=0)

    def event(kind, **fields):
        with (out / "execution_ledger.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event=kind, taipei=datetime.now(ZoneInfo("Asia/Taipei")).isoformat(),
                                         **fields), ensure_ascii=False) + "\n")
        write_json(out / "execution_counts.json", counts)

    recorder = InternalRecorder(out / "recording_lif_kernel.so", io.pfl3)
    completed = []
    try:
        for config in protocol["configurations"]:
            conn, expected = load_saved_graph(original, out / f"graph_{config}.npz")
            base = make_network(conn, model="lif", matrix_mode="csr", lif_engine="cpp",
                                gain=20.0, norm_k=2.0, bg_noise=0.0)
            assert np.array_equal(base.W, expected)
            validation["effective_graphs_equal_saved"][config] = True
            write_json(out / "validation.json", validation)
            counts["warmups_started"] += 1
            event("warmup_started", config=config)
            for _ in range(20):
                advance(base, background)
            counts["warmups_completed"] += 1
            event("warmup_completed", config=config)
            folder = out / "traces" / config
            folder.mkdir(parents=True)
            for record in records:
                net = branch(base)
                if record["branch_id"] == "B001":
                    assert all(not np.shares_memory(getattr(net, k), getattr(base, k)) for k in STATES)
                counts["branches_started"] += 1
                event("branch_started", config=config, branch_id=record["branch_id"])
                index = record["input_index"]
                stages = []
                for cue_number in ("cue1", "cue2"):
                    for _ in range(4):
                        stages.extend(cues[index, record[cue_number]])
                for _ in range(2):
                    stages.extend(common)
                for _ in range(10):
                    stages.extend(background)
                spikes, auxiliary = [], []
                for number, external in enumerate(stages, 1):
                    spikes.append(recorder.step(net, external)[:, :, 3].astype(np.uint8))
                    if number * 50 in protocol["auxiliary_anchor_ms"]:
                        auxiliary.append(np.stack([getattr(net, c)[auxiliary_indices].copy() for c in ("v", "I", "a")], axis=1))
                s = np.concatenate(spikes)
                assert s.shape == (2000, 24) and len(auxiliary) == 4
                np.savez_compressed(folder / (record["branch_id"] + ".npz"), s=s,
                    auxiliary=np.stack(auxiliary), tick=np.arange(1, 2001, dtype=np.int32))
                completed.append(dict(record, config=config))
                counts["branches_completed"] += 1
                counts["cue_prefixes_completed"] += 1
                write_csv(out / "branches.csv", completed)
                event("branch_completed", config=config, branch_id=record["branch_id"], model_s=2.0)
                if counts["branches_completed"] % 24 == 0:
                    print(f"{counts['branches_completed']}/384 complete: {config} {record['branch_id']}", flush=True)
    except Exception as exc:
        event("execution_failed", error_type=type(exc).__name__, error=str(exc))
        write_json(out / "run_status.json", dict(status="execution_failure", counts=counts))
        raise
    assert counts["branches_completed"] == 384 and counts["warmups_completed"] == 4
    elapsed = time.perf_counter() - started
    write_json(out / "run_status.json", dict(status="simulation_complete", counts=counts, elapsed_wall_s=elapsed))
    (out / "execution.md").write_text(
        f"# 执行记录\n\n开始：{protocol['created_taipei']}。构造、输入基线、运行与保存共 {elapsed:.2f} 秒，分析另计。\n\n"
        "O/W1/W2/W3 各 96 条新历史，共 384 条；每图预运行 2 s，总计 776 模型秒。无旧历史复用、无新增图、无机器人。"
        "直接复用已验证的记录内核；每图核对实际有效矩阵。L 基线加性残差、共同输入及四条件平衡见 validation.json。\n\n"
        "当前仓库的 Connectome、rate_net、online_learning 与旧 CX-W source 副本按字节一致，沿用该已有副本。"
        "实际采用 WSL root、单线程 BLAS/OMP；未修改目录权限。\n", encoding="utf-8")
    print(f"Completed 384 histories; elapsed {elapsed:.2f} s.", flush=True)


if __name__ == "__main__":
    main()
