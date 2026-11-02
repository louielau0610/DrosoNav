"""One fixed Q2-DN batch: three DN-input rewires and matched post-cue isolation."""
import argparse
import copy
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.sparse import csr_matrix

from history_q1_run import (ROOT, STATES, DELAYS, Connectome, CircuitIO, make_network,
                            branch, inputs, advance, activity, write_csv, write_json)
from history_q1_analyze import read_csv, transform

Q1 = ROOT / "results/malecns_history_v1/q1_20261026_01"
NATIVE = ("v", "I", "a")
DIAGNOSTIC = ("v_observer", "I_readout", "rho", "r")


def q1_probe():
    with np.load(Q1 / "probe_parameters.npz") as saved:
        return tuple(saved["full_dn_native_" + key].copy()
                     for key in ("mean", "sd", "keep", "weight", "intercept"))


def signed_counts(conn, syn, dn):
    return np.array([np.count_nonzero(syn[conn.sign == sign][:, dn], axis=0)
                     for sign in (-1, 0, 1)])


def rewire(original, dn, seed):
    """Bounded directed double-edge swaps, weights follow their source edge."""
    syn = original.syn.copy()
    source, target = np.nonzero(syn[:, dn])
    target = dn[target]
    weight = syn[source, target].copy()
    assert len(source) == 1875 and len(np.unique(source)) == 501
    rng = np.random.default_rng(seed)
    successes = attempts = 0
    while successes < 10 * len(source) and attempts < 100 * len(source):
        attempts += 1
        i, j = rng.integers(len(source), size=2)
        u, v, x, y = source[i], target[i], source[j], target[j]
        if u == x or v == y or original.sign[u] != original.sign[x]:
            continue
        if u == y or x == v or syn[u, y] != 0 or syn[x, v] != 0:
            continue
        syn[u, v] = syn[x, y] = 0
        syn[u, y], syn[x, v] = weight[i], weight[j]
        target[i], target[j] = y, v
        successes += 1
    old = original.syn
    not_dn = np.ones(original.n, dtype=bool)
    not_dn[dn] = False
    checks = dict(node_count_unchanged=True,
                  edge_count_equal=np.count_nonzero(old) == np.count_nonzero(syn),
                  every_in_degree_equal=np.array_equal(np.count_nonzero(old, axis=0), np.count_nonzero(syn, axis=0)),
                  every_out_degree_equal=np.array_equal(np.count_nonzero(old, axis=1), np.count_nonzero(syn, axis=1)),
                  source_weight_multisets_equal=all(np.array_equal(np.sort(old[i, old[i] > 0]), np.sort(syn[i, syn[i] > 0])) for i in range(original.n)),
                  dn_sign_source_counts_equal=np.array_equal(signed_counts(original, old, dn), signed_counts(original, syn, dn)),
                  non_dn_columns_identical=np.array_equal(old[:, not_dn], syn[:, not_dn]),
                  no_self_edges=not np.any(np.diag(syn)),
                  no_duplicate_pairs=len(set(zip(source.tolist(), target.tolist()))) == 1875)
    assert all(checks.values()), checks
    conn = copy.copy(original)
    conn.syn = syn
    conn.W = syn * conn.sign[:, None]
    col = np.abs(conn.W).sum(axis=0)
    conn.W_rel = (conn.W / np.maximum(col, 1e-6)[None, :]).astype(np.float32)
    conn.in_frac = np.clip(syn.sum(axis=0) / conn.post_total, 0, 1).astype(np.float32)
    original_edges = old[:, dn] > 0
    retained = np.count_nonzero(original_edges & (syn[:, dn] > 0))
    summary = dict(seed=seed, attempted_swaps=attempts, successful_swaps=successes,
                   success_target=18750, candidate_limit=187500,
                   original_edge_retention=retained / 1875,
                   changed_weighted_entries=int(np.count_nonzero(old != syn)), checks=checks)
    return conn, summary


def graph_artifacts(out, name, conn, effective, dn):
    pre, post = np.nonzero(conn.syn)
    np.savez_compressed(out / f"graph_{name}.npz", pre=pre, post=post,
                        raw_count=conn.syn[pre, post], effective_weight=effective[pre, post],
                        body_id=np.array(conn.body_ids), type=conn.types, side=conn.sides, sign=conn.sign)
    if name.startswith("D"):
        source, target = np.nonzero(conn.syn[:, dn])
        target = dn[target]
        write_csv(out / f"dn_edges_{name}.csv", [dict(pre_index=int(u), post_index=int(v),
                  pre_body_id=int(conn.body_ids[u]), post_body_id=int(conn.body_ids[v]),
                  raw_count=float(conn.syn[u, v]), source_sign=float(conn.sign[u])) for u, v in zip(source, target)])


def weight_summary(conn, dn, name):
    rows = []
    for i in dn:
        raw = conn.syn[:, i]
        positive = float(raw[conn.sign > 0].sum())
        negative = float(raw[conn.sign < 0].sum())
        zero = float(raw[conn.sign == 0].sum())
        signed_total = positive + negative
        rows.append(dict(config=name, dn_index=int(i), body_id=int(conn.body_ids[i]),
                         type=str(conn.types[i]), side=str(conn.sides[i]),
                         raw_in_weight=float(raw.sum()), positive_raw_weight=positive,
                         negative_raw_weight=negative, zero_sign_raw_weight=zero,
                         positive_abs_share=positive / signed_total if signed_total else None,
                         negative_abs_share=negative / signed_total if signed_total else None,
                         normalized_absolute_in_weight=float(np.abs(conn.W_rel[:, i]).sum())))
    return rows


def isolate_dn(net, dn):
    isolated = branch(net)
    isolated.W = net.W.copy()
    isolated.W[:, dn] = 0
    isolated._csr = csr_matrix(isolated.W.T)
    isolated._source_matrix = isolated._csr
    isolated._source_columns = isolated._csr.tocsc()
    return isolated


def dn_features(net, dn):
    return (np.concatenate([getattr(net, channel)[dn] for channel in NATIVE]),
            np.concatenate([getattr(net, channel)[dn] for channel in DIAGNOSTIC]))


def bridge_q1(out, records, samples, native):
    old_records = {r["sequence_id"]: r for r in read_csv(Q1 / "sequences.csv")}
    old_samples = read_csv(Q1 / "samples.csv")
    with np.load(Q1 / "features.npz") as data:
        old_x = data["dn_native"].copy()
    def key(record, delay):
        return (record["split"], int(record["theta_deg"]), float(record["amplitude"]), record["history"], float(delay))
    old_index = {key(old_records[r["sequence_id"]], r["delay_s"]): i for i, r in enumerate(old_samples)
                 if old_records[r["sequence_id"]]["config"] == "full"}
    lookup = {r["branch_id"]: r for r in records}
    new_indices = [i for i, s in enumerate(samples) if lookup[s["branch_id"]]["config"] == "O"]
    previous = [old_index[key(lookup[samples[i]["branch_id"]], samples[i]["delay_s"])] for i in new_indices]
    mean, sd, keep, w, intercept = q1_probe()
    old_z = transform(old_x[previous], mean, sd, keep)
    new_z = transform(np.asarray(native)[new_indices], mean, sd, keep)
    equal = bool(np.array_equal(old_z, new_z))
    summary = dict(quantized_features_identical=equal, rows_compared=len(new_indices),
                   raw_max_abs_difference=float(np.max(np.abs(old_x[previous] - np.asarray(native)[new_indices]))),
                   score_max_abs_difference=float(np.max(np.abs(old_z @ w + intercept - (new_z @ w + intercept)))))
    write_json(out / "q1_bridge.json", summary)
    assert equal and summary["score_max_abs_difference"] == 0, "Stop: O does not bridge frozen Q1"
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    q1_protocol = json.loads((Q1 / "protocol.json").read_text())
    protocol = dict(plan="docs/malecns_q2_dn_plan.md", q1_source=str(Q1.relative_to(ROOT)),
                    configurations=["O", "D1", "D2", "D3", "L"], seeds=[1101, 1102, 1103],
                    target_successful_swaps=18750, max_candidates=187500,
                    selection="uniform independent edge-index pairs, with replacement; reject invalid proposals",
                    planned_branches=240, branch_attempt_limit=244, independent_cue_prefixes=192,
                    delay_continuations=240, warmups=4, robot_runs=0, primary_delay_s=0.3,
                    O_probe="frozen Q1 full_dn_native, no fit", new_probes=["D1", "D2", "D3", "L"],
                    L_views=["O_fixed", "L_own"], dynamics_and_input="exact Q1 protocol, copied as q1_protocol.json",
                    L_intervention="post-cue effective DN target columns zero; preserve all nine state arrays, no renormalization/reset",
                    counting="O/L reserve two branches before one shared cue prefix; each starts its own delay",
                    score_ties="score >= 0 predicts +1", failure_policy="stop actual implementation failures; retain all valid scientific negatives")
    write_json(out / "protocol.json", protocol)
    shutil.copyfile(Q1 / "protocol.json", out / "q1_protocol.json")
    (out / "protocol.md").write_text(
        "# Q2-DN frozen protocol\n\nWritten before graph generation and simulation.\n"
        "O, D1/1101, D2/1102, D3/1103, L only. 240 condition/history branches maximum 244; 192 independent cue prefixes, 240 delays, four 2 s warmups. Robots: zero.\n"
        "Exact Q1 encoding/dynamics/scaling/rounding/ridge rules; 0.3 model s is the new primary comparison. O probe is frozen, only D1/D2/D3/L are fitted.\n"
        "Directed DN-input swaps preserve degrees, source weight multisets and per-DN source-sign edge counts; weights move with source edges. No seed selection.\n"
        "L clones O after the 0 s sample, retaining all states and cutting effective DN-input weights and C++ sparse caches only.\n"
        "No network/policy training, parameter search, new filtered probe, or additional structure condition.\n", encoding="utf-8")
    source_files = ["analysis/history_q2_dn_run.py", "analysis/history_q2_dn_analyze.py",
                    "analysis/history_q1_run.py", "analysis/history_q1_analyze.py",
                    "neural/connectome_net.py", "neural/circuit_io.py", "neural/network_factory.py",
                    "neural/lif_backend.py", "neural/lif_cpp.py", "neural/lif_kernel.cc",
                    "neural/_lif_kernel.so", "neural/rate_net.py", "neural/online_learning.py",
                    "docs/malecns_q2_dn_plan.md"]
    for relative in source_files:
        target = out / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    mean, sd, keep, w, intercept = q1_probe()
    np.savez_compressed(out / "probe_O.npz", mean=mean, sd=sd, keep=keep, weight=w, intercept=intercept)
    original = Connectome(mode="original")
    io = CircuitIO(original)  # Never construct CircuitIO from a rewired graph.
    dn = np.flatnonzero(np.char.startswith(original.types, "DN"))
    assert len(dn) == 18
    visual = np.concatenate([indices for indices, _ in io.visual.values()])
    background = inputs(io)
    with np.load(Q1 / "delay_inputs.npz") as saved:
        assert all(np.array_equal(saved[name], value) for name, value in zip(("stage1", "stage2"), background))
    for value in background:
        value.flags.writeable = False
    np.savez_compressed(out / "delay_inputs.npz", stage1=background[0], stage2=background[1])
    conditions = [(split, theta, amp) for split, angles in
                  (("fit", q1_protocol["train_theta_deg"]), ("holdout", q1_protocol["holdout_theta_deg"]))
                  for theta in angles for amp in q1_protocol["amplitudes"]]
    graphs, graph_checks = {"O": original}, {}
    for name, seed in zip(("D1", "D2", "D3"), (1101, 1102, 1103)):
        graphs[name], graph_checks[name] = rewire(original, dn, seed)
        print(f"{name}: swaps {graph_checks[name]['successful_swaps']}/{graph_checks[name]['attempted_swaps']}, retained edges {graph_checks[name]['original_edge_retention']:.3f}", flush=True)
    write_json(out / "graph_checks.json", graph_checks)
    weight_rows = [r for name, conn in graphs.items() for r in weight_summary(conn, dn, name)]
    write_csv(out / "dn_weight_summary.csv", weight_rows)
    write_json(out / "data_scope.json", dict(dataset=original.dataset, nodes=original.n,
               raw_directed_pairs=int(np.count_nonzero(original.syn)), dn_cells=18,
               dn_input_pairs=1875, dn_input_sources=501, dn_to_dn_pairs=66,
               scope="selected types only; incomplete AN/VNC and region annotations; local Q2-DN, not full Q2",
               graph_storage="complete raw edges and actual effective weights per graph; L retains raw anatomy with effective DN input zero"))
    shutil.copyfile(Q1 / "input_mapping.csv", out / "input_mapping.csv")
    write_json(out / "pfl3_mapping.json", [dict(index=int(i), phase_rad=float(p)) for i, p in zip(io.pfl3, io.pfl3_phase)])
    validation = dict(fixed_original_mapping=True, delay_inputs_identical_to_q1=True,
                      labels_excluded="input only io/theta/amplitude; features only network/DN indices",
                      timing="two 50 ms stages; 2 s warmup, 0.8 s cue, 3 s delay; no post-cue reset")
    records, samples, native, diagnostic, activity_rows = [], [], [], [], []
    counters = dict(branches_started=0, branches_completed=0, cue_prefixes_started=0,
                    cue_prefixes_completed=0, delays_started=0, delays_completed=0,
                    warmups_started=0, warmups_completed=0, new_probe_solves=0, robot_runs=0)
    def event(kind, **fields):
        with (out / "execution_ledger.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event=kind, **fields)) + "\n")
    def reserve(config, prefix_id, pair_id, split, theta, amp, history):
        assert counters["branches_started"] < 244
        counters["branches_started"] += 1
        bid = f"B{counters['branches_started']:03d}"
        records.append(dict(branch_id=bid, config=config, prefix_id=prefix_id, pair_id=pair_id,
                            split=split, theta_deg=theta, amplitude=amp, history=history,
                            label=-1 if history == "L_R" else 1))
        event("branch_started", branch_id=bid, config=config, prefix_id=prefix_id)
        return bid
    def sample(net, bid, delay):
        samples.append(dict(row=len(samples), branch_id=bid, delay_s=delay))
        x, extra = dn_features(net, dn)
        native.append(x)
        diagnostic.append(extra)
        snapshot = activity(net, visual, dn)
        for population in ("visual", "dn"):
            activity_rows.append(dict(branch_id=bid, delay_s=delay, population=population, **snapshot[population]))
    for name, conn in graphs.items():
        event("warmup_started", graph=name)
        counters["warmups_started"] += 1
        base = make_network(conn, model="lif", matrix_mode="csr", lif_engine="cpp",
                            gain=20.0, norm_k=2.0, bg_noise=0.0, recurrence_mode="full")
        graph_artifacts(out, name, conn, base.W, dn)
        for _ in range(20):
            advance(base, background)
        counters["warmups_completed"] += 1
        event("warmup_completed", graph=name, model_s=2.0)
        for condition_index, (split, theta, amp) in enumerate(conditions):
            nets = [branch(base), branch(base)]
            if condition_index == 0:
                assert all(np.array_equal(getattr(nets[0], k), getattr(nets[1], k)) and
                           not np.shares_memory(getattr(nets[0], k), getattr(nets[1], k)) for k in STATES)
            for history_index, (history, angles) in enumerate((("L_R", (theta, -theta)), ("R_L", (-theta, theta)))):
                prefix_id = f"P{counters['cue_prefixes_started'] + 1:03d}"
                pair_id = f"{split}_{theta}_{amp}"
                bid = reserve(name, prefix_id, pair_id, split, theta, amp, history)
                lid = reserve("L", prefix_id, pair_id, split, theta, amp, history) if name == "O" else None
                counters["cue_prefixes_started"] += 1
                event("cue_prefix_started", prefix_id=prefix_id, graph=name)
                net = nets[history_index]
                for angle in angles:
                    cue = inputs(io, angle, amp)
                    for _ in range(4):
                        advance(net, cue)
                counters["cue_prefixes_completed"] += 1
                event("cue_prefix_completed", prefix_id=prefix_id, model_s=0.8)
                sample(net, bid, 0.0)
                continuations = [(bid, net)]
                isolated = None
                if lid:
                    isolated = isolate_dn(net, dn)
                    sample(isolated, lid, 0.0)
                    continuations.append((lid, isolated))
                    if condition_index == 0 and history_index == 0:
                        same = all(np.array_equal(getattr(net, k), getattr(isolated, k)) and
                                   not np.shares_memory(getattr(net, k), getattr(isolated, k)) for k in STATES)
                        assert same and isolated.rate is isolated.r
                        assert not np.shares_memory(isolated.W, net.W)
                        assert not np.any(isolated.W[:, dn]) and isolated._csr[dn].nnz == 0
                        assert (isolated._source_columns - isolated._csr.tocsc()).nnz == 0
                        assert (net._csr - csr_matrix(net.W.T)).nnz == 0
                        other = np.ones(conn.n, dtype=bool)
                        other[dn] = False
                        assert np.array_equal(net.W[:, other], isolated.W[:, other])
                        assert np.array_equal(net.W, (conn.W_rel * 20.0).astype(np.float64))
                        pending_state = {k: getattr(isolated, k).copy() for k in STATES}
                        validation["first_O_L"] = dict(full_states_identical_independent=True,
                            rate_alias_correct=True, dense_csr_cpp_dn_input_zero=True,
                            O_dense_sparse_unchanged=True, non_dn_weights_unchanged=True)
                        graph_artifacts(out, "L", conn, isolated.W, dn)
                for current_id, current in continuations:
                    counters["delays_started"] += 1
                    event("delay_started", branch_id=current_id)
                    for cycle in range(1, 31):
                        advance(current, background)
                        if cycle in (1, 3, 10, 30):
                            sample(current, current_id, cycle / 10)
                    counters["delays_completed"] += 1
                    counters["branches_completed"] += 1
                    event("branch_completed", branch_id=current_id, model_delay_s=3.0)
                    if name == "O" and condition_index == 0 and history_index == 0 and current_id == bid:
                        assert all(np.array_equal(getattr(isolated, k), pending_state[k]) for k in STATES)
                        validation["first_O_L"]["O_advance_did_not_modify_L"] = True
            if condition_index == 0:
                assert all(not np.shares_memory(getattr(nets[0], k), getattr(base, k)) for k in STATES)
            print(f"{counters['branches_completed']}/240 branches: {name} {pair_id}", flush=True)
        if name == "O":
            validation["q1_bridge"] = bridge_q1(out, records, samples, native)
            print("O bridges Q1: all quantized features and frozen-probe scores identical.", flush=True)
    assert counters["branches_completed"] == 240 and counters["cue_prefixes_completed"] == 192
    assert counters["delays_completed"] == 240 and counters["warmups_completed"] == 4
    assert len(samples) == 1200
    write_csv(out / "branches.csv", records)
    write_csv(out / "samples.csv", samples)
    write_csv(out / "activity.csv", activity_rows)
    np.savez_compressed(out / "features.npz", dn_native=np.stack(native), dn_diagnostic=np.stack(diagnostic))
    write_json(out / "feature_catalog.json", dict(native_channels=list(NATIVE), diagnostic_channels=list(DIAGNOSTIC),
               columns_order="channel-major, original DN node order", dn_indices=dn.tolist(),
               dn_body_ids=[int(conn.body_ids[i]) for i in dn]))
    validation["counts"] = counters
    write_json(out / "validation.json", validation)
    write_json(out / "execution_counts.json", counters)
    print("Completed 240 branches, 192 cue prefixes, 240 delays, four warmups; robots zero.", flush=True)


if __name__ == "__main__":
    main()
