"""Fixed Q1 offline protocol; no navigation imports, policy, or parameter search."""
import argparse
import copy
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "neural"))
from connectome_net import Connectome
from circuit_io import CircuitIO
from network_factory import make_network

STATES = ("v", "v_observer", "s", "refrac", "I", "I_readout", "a", "rho", "r")
DELAYS = (0.0, 0.1, 0.3, 1.0, 3.0)
GROUPS = ("dn_native", "indirect_native", "dn_filter")
CHANNELS = {"dn_native": ("v", "I", "a"),
            "indirect_native": ("v", "I", "a"),
            "dn_filter": ("v_observer", "I_readout", "r")}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def branch(base):
    """Share fixed matrices; copy every mutable dynamic state, without reset."""
    net = copy.copy(base)
    for name in STATES:
        setattr(net, name, getattr(base, name).copy())
    net.rate = net.r
    return net


def inputs(io, theta=None, amplitude=0.0):
    first = io.external_input(heading=0.0, goal=0.0, heading_drive=60.0, goal_drive=0.0)
    if theta is not None:
        for indices, azimuth in io.visual.values():
            gaussian = amplitude * np.exp(-0.5 * ((azimuth - np.deg2rad(theta))
                                                   / np.deg2rad(12.0)) ** 2)
            first[indices] += (0.6 * gaussian).astype(np.float32)
    second = first.copy()
    second[io.pfl3] += (8.0 * np.clip(np.cos(io.pfl3_phase), 0.0, 1.0)).astype(np.float32)
    return first, second


def advance(net, pair):
    for external in pair:
        net.step(external, n=10)  # 10 * 5 ms = 50 ms per stage, 100 ms per cycle.


def selections(conn):
    dn = np.flatnonzero(np.char.startswith(conn.types, "DN"))
    assert len(dn) == 18
    excluded = np.isin(conn.types, ("LC4", "LPLC2", "EPG", "PFL3"))
    keys = sorted(set(zip(conn.types[~excluded], conn.sides[~excluded])))
    indirect = [(str(t), str(side), np.flatnonzero((conn.types == t) & (conn.sides == side)))
                for t, side in keys]
    catalog = {}
    for group in GROUPS:
        columns = []
        for channel in CHANNELS[group]:
            if group == "indirect_native":
                columns.extend(dict(channel=channel, type=t, side=side, count=len(idx))
                               for t, side, idx in indirect)
            else:
                columns.extend(dict(channel=channel, body_id=int(conn.body_ids[i]),
                                    type=str(conn.types[i]), side=str(conn.sides[i])) for i in dn)
        catalog[group] = columns
    return dn, indirect, catalog


def features(net, dn, indirect):
    result = {}
    for group in GROUPS:
        if group == "indirect_native":
            result[group] = np.array([getattr(net, channel)[idx].mean()
                                     for channel in CHANNELS[group] for _, _, idx in indirect])
        else:
            result[group] = np.concatenate([getattr(net, channel)[dn] for channel in CHANNELS[group]])
    return result


def activity(net, visual, dn):
    out = {}
    for name, indices in (("all", np.arange(net.n)), ("visual", visual), ("dn", dn)):
        out[name] = dict(rho_mean_hz=float(net.rho[indices].mean()),
                         rho_max_hz=float(net.rho[indices].max()),
                         rho_min_hz=float(net.rho[indices].min()),
                         adaptation_mean=float(net.a[indices].mean()),
                         voltage_mean=float(net.v[indices].mean()))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    protocol = dict(plan="docs/malecns_history_plan.md, sections 3–6",
                    configurations=["full", "none"], model="lif", matrix="csr", engine="cpp",
                    gain=20.0, norm_k=2.0, bg_noise=0.0, dt_s=0.005, internal_dt_s=0.001,
                    stage_s=0.05, stages_per_cycle=2, heading_rad=0.0, heading_drive=60.0,
                    visual_gain=0.6, gaussian_sigma_deg=12.0, pfl3_stage2_gain=8.0,
                    pfl3_fixed_goal_rad=0.0, warmup_s=2.0, cue_s=[0.4, 0.4], delay_s=3.0,
                    sample_delay_s=list(DELAYS), train_theta_deg=list(range(40, 91, 10)),
                    holdout_theta_deg=list(range(45, 96, 10)), amplitudes=[0.6, 1.0],
                    histories=["L_R", "R_L"], label="last L = +1, last R = -1",
                    planned_sequences=96, attempts_limit=100, robot_runs=0,
                    probe_objective="mean((Xw+b-y)^2) + 1.0*sum(w*w); intercept unpenalized",
                    scaling="fit-set 0 s mean and population SD; drop exact zero SD",
                    quantization="np.rint(z/0.01)*0.01, ties to even; unchanged for evaluation",
                    probe_fit="one per group/configuration, all five fit-set times pooled; six total",
                    decision="score >= 0 predicts +1; zero score ties favor +1",
                    activity_gate="stop if no visual adaptation response or all neurons near refractory rate ceiling",
                    activity_gate_ceiling_fraction=0.9,
                    assumptions="existing NT signs, positive-input floor/tanh, column normalization, type normalization, centroid azimuth proxy",
                    old_clock="old controller: nominal 50 ms wall/control cycle, about 100 ms model time; Q1 uses model time only")
    write_json(out / "protocol.json", protocol)
    (out / "protocol.md").write_text(
        "# Frozen Q1 protocol\n\nFrozen before the first sequence. Numerical settings and probe rules: protocol.json.\n"
        "Only original/full and same-node/none; fixed encoding and dynamics. 96 planned sequences; 100 total attempts maximum; zero robot runs.\n"
        "20 background cycles; 4 L + 4 R or 4 R + 4 L cycles; 30 common delay cycles. Each cycle has two 50 ms stages.\n"
        "The same original CircuitIO mapping supplies all sequences. Gaussian input is evaluated directly at mapped neuron azimuths.\n"
        "Labels appear only in sequences.csv. samples.csv maps feature rows to sequence/time; features.npz contains only neural states.\n"
        "No parameters will be adjusted from results. First planned condition is reused for section 6 encoding validation.\n",
        encoding="utf-8")
    source = out / "source"
    for relative in ("analysis/history_q1_run.py", "analysis/history_q1_analyze.py",
                     "neural/connectome_net.py", "neural/circuit_io.py", "neural/network_factory.py",
                     "neural/lif_backend.py", "neural/lif_cpp.py", "neural/lif_kernel.cc",
                     "neural/rate_net.py", "neural/online_learning.py", "docs/malecns_history_plan.md"):
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    shutil.copyfile(ROOT / "neural/_lif_kernel.so", source / "neural/_lif_kernel.so")
    conn = Connectome(mode="original")
    io = CircuitIO(conn)
    dn, indirect, catalog = selections(conn)
    visual = np.concatenate([indices for indices, _ in io.visual.values()])
    assert len(visual) == 311
    write_json(out / "feature_catalog.json", catalog)
    write_csv(out / "input_mapping.csv", [dict(index=int(i), body_id=int(conn.body_ids[i]),
              type=str(conn.types[i]), azimuth_rad=float(az))
              for indices, azimuth in io.visual.values() for i, az in zip(indices, azimuth)])
    write_json(out / "pfl3_mapping.json", [dict(index=int(i), phase_rad=float(p))
                                          for i, p in zip(io.pfl3, io.pfl3_phase)])
    write_json(out / "data_scope.json", dict(dataset=conn.dataset, nodes=conn.n,
               directed_pairs=65374, dn_cells=len(dn), mdn_cells=len(conn.of_type("MDN")),
               indirect_type_side_groups=len(indirect), direct_visual_cells=len(visual),
               subgraph="selected visual/CX/DN types, not full CNS; incomplete regional/AN/VNC annotations",
               data_files=["connectome/malecns_subgraph.json", "connectome/malecns_centroids.json"],
               source_storage="read-only original data; frozen source and kernel copied, byte comparison recorded; no identity digests"))
    assert all((ROOT / p.relative_to(source)).read_bytes() == p.read_bytes()
               for p in source.rglob("*") if p.is_file())
    background = inputs(io)
    # One section-6 input audit over the fixed schedule, before any sequence.
    input_checks = []
    conditions = [(split, theta, amp) for split, angles in
                  (("fit", range(40, 91, 10)), ("holdout", range(45, 96, 10)))
                  for theta in angles for amp in (0.6, 1.0)]
    for split, theta, amp in conditions:
        left, right = inputs(io, theta, amp), inputs(io, -theta, amp)
        cumulative_match = all(np.array_equal(4 * (l.astype(float) + r), 4 * (r.astype(float) + l))
                               for l, r in zip(left, right))
        assert cumulative_match
        input_checks.append(dict(split=split, theta_deg=theta, amplitude=amp,
                                 cue_per_cell_totals_equal=cumulative_match))
    # Both histories use these same complete immutable delay arrays, not regenerated cues.
    for vector in background:
        vector.flags.writeable = False
    np.savez_compressed(out / "delay_inputs.npz", stage1=background[0], stage2=background[1])
    validation = dict(source_copies_equal=True, input_checks=input_checks,
                      delay_inputs_elementwise_equal=True,
                      labels_excluded="inputs accept only io/theta/amplitude; feature extraction accepts only network/selections",
                      timing="warmup 40 stage calls; each history 76 calls / 3800 internal ticks / 3.8 model s; no post-cue reset",
                      configurations={})
    records, rows, summaries = [], [], []
    arrays = {group: [] for group in GROUPS}
    ledger = out / "attempts.jsonl"
    attempts = 0
    for config in ("full", "none"):
        base = make_network(conn, model="lif", matrix_mode="csr", lif_engine="cpp",
                            gain=20.0, norm_k=2.0, bg_noise=0.0, recurrence_mode=config)
        warm_tail = []
        for cycle in range(20):
            advance(base, background)
            if cycle >= 15:
                warm_tail.append(activity(base, visual, dn))
        baseline = {name: getattr(base, name).copy() for name in STATES}
        config_check = dict(warmup_last_0_5_s=warm_tail)
        validation["configurations"][config] = config_check
        for condition_number, (split, theta, amp) in enumerate(conditions):
            pair_id = f"{split}_{theta}_{amp}"
            nets = [branch(base), branch(base)]
            if condition_number == 0:
                assert all(np.array_equal(getattr(nets[0], k), getattr(nets[1], k))
                           and not np.shares_memory(getattr(nets[0], k), getattr(nets[1], k))
                           and not np.shares_memory(getattr(nets[0], k), getattr(base, k)) for k in STATES)
                config_check["branches_initially_equal_independent_arrays"] = True
            first_checks = []
            for history_number, (history, cue_angles) in enumerate((("L_R", (theta, -theta)),
                                                                   ("R_L", (-theta, theta)))):
                assert attempts < 100
                attempts += 1
                sequence_id = f"S{attempts:03d}"
                with ledger.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(dict(attempt=attempts, sequence_id=sequence_id,
                                 config=config, pair_id=pair_id, status="started")) + "\n")
                net = nets[history_number]
                cue_summary = []
                for angle in cue_angles:
                    cue = inputs(io, angle, amp)
                    for _ in range(4):
                        advance(net, cue)
                    cue_summary.append(activity(net, visual, dn))
                    if condition_number == 0:
                        first_checks.append(dict(history=history, cue_angle_deg=angle,
                                                 visual_a_change=float(np.max(np.abs(net.a[visual] - base.a[visual]))),
                                                 dn_state=features(net, dn, indirect)["dn_native"].tolist()))
                record = dict(sequence_id=sequence_id, config=config, pair_id=pair_id, split=split,
                              theta_deg=theta, amplitude=amp, history=history,
                              label=-1 if history == "L_R" else 1)
                records.append(record)
                def sample(delay):
                    rows.append(dict(row=len(rows), sequence_id=sequence_id, delay_s=delay))
                    state = features(net, dn, indirect)
                    for group in GROUPS:
                        arrays[group].append(state[group])
                sample(0.0)
                for cycle in range(1, 31):
                    advance(net, background)
                    if cycle in (1, 3, 10, 30):
                        sample(cycle / 10)
                summaries.append(dict(sequence_id=sequence_id, cues=cue_summary,
                                      final_delay=activity(net, visual, dn)))
                with ledger.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(dict(attempt=attempts, sequence_id=sequence_id,
                                                 status="completed", feature_rows=5)) + "\n")
                if condition_number == 0 and history_number == 0:
                    assert all(np.array_equal(getattr(nets[1], k), baseline[k]) and
                               np.array_equal(getattr(base, k), baseline[k]) for k in STATES)
                    config_check["running_first_branch_did_not_overwrite_second_or_base"] = True
            if condition_number == 0:
                config_check["cue_checks"] = first_checks
                config_check["visual_responded"] = all(x["visual_a_change"] > 0 for x in first_checks)
                dn_states = [np.array(x["dn_state"]) for x in first_checks]
                config_check["dn_cue_order_max_abs_difference"] = float(np.max(np.abs(dn_states[1] - dn_states[3])))
                ceiling = 1.0 / ((base.refrac_steps + 1) * base.DT_INTERNAL)
                config_check["all_network_saturated"] = all(
                    cue["all"]["rho_min_hz"] >= 0.9 * ceiling
                    for summary in summaries[-2:] for cue in summary["cues"])
                write_json(out / "validation.json", validation)
                if not config_check["visual_responded"] or config_check["all_network_saturated"]:
                    write_csv(out / "sequences.csv", records)
                    write_csv(out / "samples.csv", rows)
                    np.savez_compressed(out / "features.npz", **{k: np.stack(v) for k, v in arrays.items()})
                    write_json(out / "activity.json", summaries)
                    write_json(out / "stopped.json", dict(attempts=attempts, reason="encoding/workpoint gate failed"))
                    raise RuntimeError("Q1 encoding/workpoint unsuitable; stop without tuning")
                print(f"{config}: first planned pair passed encoding/input/state checks; DN cue delta={config_check['dn_cue_order_max_abs_difference']:.6g}", flush=True)
            print(f"{attempts}/96 completed: {config} {pair_id}", flush=True)
    assert attempts == 96 and len(rows) == 480
    write_csv(out / "sequences.csv", records)
    write_csv(out / "samples.csv", rows)
    np.savez_compressed(out / "features.npz", **{k: np.stack(v) for k, v in arrays.items()})
    write_json(out / "activity.json", summaries)
    validation["completed_sequences"] = attempts
    validation["feature_rows"] = len(rows)
    validation["failures"] = 0
    write_json(out / "validation.json", validation)
    print(f"Saved {attempts} sequences; zero robot runs. Analyze separately.", flush=True)


if __name__ == "__main__":
    main()
