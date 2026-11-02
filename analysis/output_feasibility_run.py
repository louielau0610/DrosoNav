"""Run exactly 48 frozen Original histories with passive 1 ms observations."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import time
from zoneinfo import ZoneInfo

import numpy as np

from history_q1_run import ROOT, STATES, Connectome, CircuitIO, make_network, branch, advance, write_csv, write_json
from history_q2_cx_run import CORE_TYPES, direction_inputs, save_graph
from output_feasibility_recording import InternalRecorder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    protocol = dict(
        plan="docs/next_action_plan.md", status="frozen before model advance",
        graph="Original only", model="lif", matrix="csr", engine="cpp",
        gain=20.0, norm_k=2.0, bg_noise=0.0, internal_dt_s=0.001,
        outer_dt_s=0.005, stage_s=0.05, stages=2, warmup_s=2.0,
        cue_s=[0.4, 0.4], delay_s=3.0, heading_peak=60.0,
        fit_theta=list(range(40, 91, 10)), holdout_theta=list(range(45, 96, 10)),
        amplitudes=[0.6, 1.0], visual_drive=0.0, delay_heading_drive=0.0,
        stage2_background="fixed original PFL3 8*clip(cos(phase),0,1)",
        planned_pairs=24, planned_histories=48, new_probe_fits=0,
        rewires=0, robot_runs=0, state_anchors_s=[0, 0.1, 0.3, 1, 3],
        delay_windows_s=[[0, 0.1], [0.1, 0.3], [0.3, 1], [1, 3]],
        primary_window_s=[0.1, 0.3], window_boundary="left open, right closed",
        channels=["v", "I", "a", "s", "rho"], record="after every internal update",
        label="last +theta = +1; analysis metadata only",
        sign="right count minus left count; no action correctness assumed",
        split="old source labels only; no new independent holdout claim",
        representative_plot="first planned pair, not selected by result",
        created_taipei=datetime.now(ZoneInfo("Asia/Taipei")).isoformat())
    write_json(out / "protocol.json", protocol)
    (out / "protocol.md").write_text(
        "# Frozen output feasibility protocol\n\n"
        "48 Original histories; no fitted readout, rewiring, parameter search or robot.\n"
        "Reuse Q2-CX direction conditions and both 50 ms stages.\n"
        "Observe E/H/PFL2/PFL3/DNa02 v/I/a/s/rho every internal 1 ms update.\n"
        "Primary output window: (0.1, 0.3] s after cue removal; retain all 3 s.\n"
        "Details and source labels: protocol.json and source/docs/next_action_plan.md.\n",
        encoding="utf-8")
    sources = ["analysis/output_feasibility_run.py", "analysis/output_feasibility_analyze.py",
               "analysis/output_feasibility_recording.py", "analysis/history_q1_run.py",
               "analysis/history_q2_cx_run.py", "analysis/history_q1_analyze.py",
               "neural/lif_kernel.cc", "neural/lif_cpp.py", "neural/lif_backend.py",
               "neural/network_factory.py", "neural/circuit_io.py", "neural/rate_net.py",
               "neural/online_learning.py", "docs/next_action_plan.md"]
    for relative in sources:
        target = out / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    shutil.copyfile(ROOT / "neural/_lif_kernel.so", out / "baseline_lif_kernel.so")
    build = ["g++", "-O3", "-shared", "-fPIC", "-std=c++11",
             str(out / "source/neural/lif_kernel.cc"), "-o", str(out / "recording_lif_kernel.so")]
    built = subprocess.run(build, capture_output=True, text=True)
    (out / "build.log").write_text(built.stdout + built.stderr, encoding="utf-8")
    built.check_returncode()
    write_json(out / "build.json", dict(command=build, original_binary_overwritten=False))

    counts = dict(warmups_started=0, warmups_completed=0, validation_sequences_started=0,
                  validation_sequences_completed=0, branches_started=0, branches_completed=0,
                  cue_prefixes_completed=0, probe_fits=0, rewires=0, robot_runs=0)
    ledger = out / "execution_ledger.jsonl"

    def event(kind, **fields):
        import json
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event=kind,
                taipei=datetime.now(ZoneInfo("Asia/Taipei")).isoformat(), **fields), ensure_ascii=False) + "\n")
        write_json(out / "execution_counts.json", counts)

    conn = Connectome(mode="original")
    io = CircuitIO(conn)
    core = conn.of_type(*CORE_TYPES)
    groups = dict(E=io.epg, H=core[conn.types[core] != "EPG"],
                  PFL2=conn.of_type("PFL2"), PFL3=io.pfl3, D=conn.of_type("DNa02"))
    assert [len(groups[k]) for k in groups] == [46, 102, 12, 24, 2]
    assert len(io.dna02_L) == len(io.dna02_R) == 1
    observed = np.sort(np.concatenate(list(groups.values())))
    group_columns = {k: np.flatnonzero(np.isin(observed, v)).tolist() for k, v in groups.items()}
    write_json(out / "catalog.json", dict(indices=observed.tolist(), groups=group_columns,
        channels=protocol["channels"], dna02_left=io.dna02_L.tolist(), dna02_right=io.dna02_R.tolist(),
        time="tick 1 = 1 ms after cue onset; delay_ms = tick - 800",
        dataset=conn.dataset, network_nodes=conn.n))
    write_csv(out / "nodes.csv", [dict(column=j, index=int(i), body_id=int(conn.body_ids[i]),
        type=str(conn.types[i]), side=str(conn.sides[i]), sign=float(conn.sign[i]),
        group=next(k for k, v in groups.items() if i in v)) for j, i in enumerate(observed)])
    write_csv(out / "input_mapping.csv", [dict(population=name, index=int(i), phase_rad=float(p))
        for name, idx, phases in (("EPG", io.epg, io.epg_phase), ("PFL3", io.pfl3, io.pfl3_phase))
        for i, p in zip(idx, phases)])
    base = make_network(conn, model="lif", matrix_mode="csr", lif_engine="cpp",
                        gain=20.0, norm_k=2.0, bg_noise=0.0)
    save_graph(out, "O", conn, base.W, core)
    conditions = [(split, theta, amp) for split, angles in
        (("fit", protocol["fit_theta"]), ("holdout", protocol["holdout_theta"]))
        for theta in angles for amp in protocol["amplitudes"]]
    background = direction_inputs(io)
    cue_vectors = np.array([[direction_inputs(io, theta, amp), direction_inputs(io, -theta, amp)]
                            for _, theta, amp in conditions])
    cue_currents = np.array([[[base._ext_current(v) for v in stage_pair]
                             for stage_pair in pair] for pair in cue_vectors])
    reference = np.load(ROOT / "results/malecns_history_v1/q2_cx_20261026_02/cue_inputs.npz")
    delay_reference = np.load(ROOT / "results/malecns_history_v1/q2_cx_20261026_02/delay_inputs.npz")
    assert np.array_equal(cue_vectors, reference["external"])
    assert np.array_equal(cue_currents, reference["transformed"])
    assert all(np.array_equal(background[s], delay_reference[f"stage{s + 1}"]) for s in (0, 1))
    validation = dict(input_vectors_and_transformed_currents_equal_frozen_Q2_CX=True,
                      delay_vectors_equal_frozen_Q2_CX=True, observed_cells=len(observed))
    np.savez_compressed(out / "inputs.npz", cue_external=cue_vectors, cue_current=cue_currents,
                        delay_external=np.array(background),
                        delay_current=np.array([base._ext_current(v) for v in background]))
    write_csv(out / "input_conditions.csv", [dict(input_index=i, split=s, theta_deg=t, amplitude=a)
                                            for i, (s, t, a) in enumerate(conditions)])
    counts["warmups_started"] += 1
    event("warmup_started")
    for _ in range(20):
        advance(base, background)
    counts["warmups_completed"] += 1
    event("warmup_completed", model_s=2.0)
    np.savez_compressed(out / "warmup_state.npz", **{k: getattr(base, k) for k in STATES})
    recorder = InternalRecorder(out / "recording_lif_kernel.so", observed)

    counts["validation_sequences_started"] += 1
    event("recorder_validation_started", simulated_model_s_per_path=0.1)
    ordinary, monitored = branch(base), branch(base)
    validation_trace = []
    for external in cue_vectors[0, 0]:
        ordinary.step(external, n=10)
        trace = recorder.step(monitored, external)
        validation_trace.append(trace)
        assert all(np.array_equal(getattr(ordinary, k), getattr(monitored, k)) for k in STATES)
        for channel, name in enumerate(("v", "I", "a", "s", "rho")):
            assert np.array_equal(trace[-1, :, channel], getattr(monitored, name)[observed])
    validation_trace = np.concatenate(validation_trace)
    assert np.all(np.isin(validation_trace[:, :, 3], (0, 1)))
    rho_before = np.vstack((base.rho[observed], validation_trace[:-1, :, 4]))
    rho_expected = rho_before + monitored.pars[10] * (validation_trace[:, :, 3] / 0.001 - rho_before)
    assert np.array_equal(rho_expected, validation_trace[:, :, 4])
    validation.update(recorder_bitwise_equal_to_frozen_binary_all_nine_states=True,
                      observed_last_tick_equals_native_state=True,
                      rho_recurrence_agrees_with_all_recorded_spikes=True,
                      validation_internal_steps=100,
                      validation_observed_spikes=int(validation_trace[:, :, 3].sum()))
    counts["validation_sequences_completed"] += 1
    event("recorder_validation_completed")
    write_json(out / "validation.json", validation)
    print("Recorder: exact frozen-binary state match; 100 internal steps verified.", flush=True)

    records = []
    trace_dir = out / "traces"
    trace_dir.mkdir()
    try:
        for condition, (split, theta, amp) in enumerate(conditions):
            for order, history in enumerate(("plus_minus", "minus_plus")):
                net = branch(base)
                if condition == order == 0:
                    assert all(not np.shares_memory(getattr(net, k), getattr(base, k)) for k in STATES)
                    assert net.rate is net.r
                record = dict(branch_id=f"B{len(records) + 1:03d}", pair_id=f"P{condition + 1:02d}",
                              input_index=condition, split=split, theta_deg=theta, amplitude=amp,
                              history=history, label=-1 if order == 0 else 1)
                counts["branches_started"] += 1
                event("branch_started", **record)
                chunks = []
                for sign_index in ((0, 1) if order == 0 else (1, 0)):
                    for _ in range(4):
                        for external in cue_vectors[condition, sign_index]:
                            chunks.append(recorder.step(net, external))
                counts["cue_prefixes_completed"] += 1
                event("cue_completed", branch_id=record["branch_id"])
                for _ in range(30):
                    for external in background:
                        chunks.append(recorder.step(net, external))
                values = np.concatenate(chunks)
                assert values.shape == (3800, len(observed), 5)
                if condition == 0:
                    epg = group_columns["E"]
                    assert values[:800, epg, 3].sum() > 0
                    validation[history + "_cue_epg_spikes"] = int(values[:800, epg, 3].sum())
                    validation["first_pair_clone_independent"] = all(
                        np.array_equal(getattr(base, k), np.load(out / "warmup_state.npz")[k]) for k in STATES)
                    assert validation["first_pair_clone_independent"]
                    write_json(out / "validation.json", validation)
                np.savez_compressed(trace_dir / (record["branch_id"] + ".npz"),
                    tick=np.arange(1, 3801, dtype=np.int32), indices=observed,
                    v=values[:, :, 0], I=values[:, :, 1], a=values[:, :, 2],
                    s=values[:, :, 3].astype(np.uint8), rho=values[:, :, 4])
                records.append(record)
                counts["branches_completed"] += 1
                write_csv(out / "branches.csv", records)
                event("branch_completed", branch_id=record["branch_id"], model_s=3.8)
            print(f"{counts['branches_completed']}/48 histories saved: {split} theta={theta} amplitude={amp}", flush=True)
    except Exception as exc:
        event("execution_failed", error_type=type(exc).__name__, error=str(exc))
        write_json(out / "run_status.json", dict(status="execution failure", counts=counts))
        raise
    assert counts["branches_completed"] == 48
    duration = time.perf_counter() - started
    write_json(out / "run_status.json", dict(status="completed", elapsed_wall_s=duration, counts=counts))
    (out / "execution.md").write_text(
        "# Execution\n\n"
        f"Completed: {protocol['created_taipei']} start (Asia/Taipei).\n"
        f"Elapsed wall time including build and saving: {duration:.2f} s.\n"
        "One 2 s warmup; 48 complete 0.8 s cue + 3 s delay histories.\n"
        "One recorder comparison: two 0.1 s paths, separate from research histories.\n"
        "Recorder path matched the existing frozen binary in all nine dynamic states.\n"
        "The baseline binary was preserved; the recording library was built in this result folder.\n"
        "No fitted probes, rewires, parameter search, robots, or scientific-negative reruns.\n",
        encoding="utf-8")
    print(f"Completed 48 histories in {duration:.2f} wall seconds; analyze saved traces once.", flush=True)


if __name__ == "__main__":
    main()
