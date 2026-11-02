"""One Q2-CX-W batch: equal-count core swaps; reuse the saved O reference."""
import argparse
import copy
import json
from pathlib import Path
import shutil

import numpy as np

from history_q1_run import ROOT, STATES, branch, advance, make_network, Connectome, write_csv, write_json
from history_q1_analyze import read_csv
from history_q2_cx_run import CORE_TYPES, features, activity, save_graph

REFERENCE = ROOT / "results/malecns_history_v1/q2_cx_20261026_02"


def rewire_equal_counts(original, core, seed):
    old = original.syn
    syn = old.copy()
    i, j = np.nonzero(old[np.ix_(core, core)])
    source, target = core[i].copy(), core[j].copy()
    weight = old[source, target].copy()
    assert len(source) == 8910
    buckets = {}
    for k, (u, v, w) in enumerate(zip(source, target, weight)):
        key = (str(original.types[u]), float(original.sign[u]), str(original.types[v]), float(w))
        buckets.setdefault(key, []).append(k)
    keys = sorted(buckets)
    members = [np.array(buckets[k]) for k in keys]
    probability = np.array([len(b) for b in members], dtype=float) / len(source)
    rng = np.random.default_rng(seed)
    successes = attempts = 0
    while successes < 89100 and attempts < 891000:
        attempts += 1
        bucket = members[rng.choice(len(members), p=probability)]
        a, b = bucket[rng.integers(len(bucket), size=2)]
        u, v, x, y = source[a], target[a], source[b], target[b]
        if u == x or v == y or x == v or u == y or syn[x, v] or syn[u, y]:
            continue
        syn[u, v] = syn[x, y] = 0
        syn[x, v], syn[u, y] = weight[a], weight[b]
        source[a], source[b] = x, u
        successes += 1
    conn = copy.copy(original)
    conn.syn = syn
    conn.W = syn * conn.sign[:, None]
    total = np.abs(conn.W).sum(axis=0)
    conn.W_rel = (conn.W / np.maximum(total, 1e-6)[None, :]).astype(np.float32)
    conn.in_frac = np.clip(syn.sum(axis=0) / conn.post_total, 0, 1).astype(np.float32)
    mask = np.zeros_like(old, dtype=bool)
    mask[np.ix_(core, core)] = True
    groups = [original.of_type(t) for t in CORE_TYPES]
    checks = dict(node_order_unchanged=True,
        edge_count_equal=np.count_nonzero(old) == np.count_nonzero(syn),
        all_in_degrees_equal=np.array_equal(np.count_nonzero(old, axis=0), np.count_nonzero(syn, axis=0)),
        all_out_degrees_equal=np.array_equal(np.count_nonzero(old, axis=1), np.count_nonzero(syn, axis=1)),
        all_target_raw_weight_sets_equal=np.array_equal(np.sort(old, axis=0), np.sort(syn, axis=0)),
        all_source_raw_weight_sets_equal=np.array_equal(np.sort(old, axis=1), np.sort(syn, axis=1)),
        per_target_source_type_weights_equal=all(np.array_equal(np.sort(old[idx], axis=0), np.sort(syn[idx], axis=0)) for idx in groups),
        per_source_target_type_weights_equal=all(np.array_equal(np.sort(old[:, idx], axis=1), np.sort(syn[:, idx], axis=1)) for idx in groups),
        all_raw_in_strengths_equal=np.array_equal(old.sum(axis=0), syn.sum(axis=0)),
        all_raw_out_strengths_equal=np.array_equal(old.sum(axis=1), syn.sum(axis=1)),
        target_positive_weights_equal=np.array_equal(np.maximum(original.W, 0).sum(axis=0), np.maximum(conn.W, 0).sum(axis=0)),
        target_negative_weights_equal=np.array_equal(np.minimum(original.W, 0).sum(axis=0), np.minimum(conn.W, 0).sum(axis=0)),
        target_effective_weight_sets_equal=np.array_equal(np.sort(original.W_rel[:, core], axis=0), np.sort(conn.W_rel[:, core], axis=0)),
        outside_raw_identical=np.array_equal(old[~mask], syn[~mask]),
        outside_effective_identical=np.array_equal(original.W_rel[~mask], conn.W_rel[~mask]),
        no_self_edges=not np.any(np.diag(syn)),
        no_duplicate_pairs=len(set(zip(source.tolist(), target.tolist()))) == 8910)
    assert all(checks.values()), checks
    blocks = []
    for pre_type in CORE_TYPES:
        for post_type in CORE_TYPES:
            ix = np.ix_(original.of_type(pre_type), original.of_type(post_type))
            before, after = old[ix], syn[ix]
            blocks.append(dict(source_type=pre_type, target_type=post_type,
                edges_before=int(np.count_nonzero(before)), edges_after=int(np.count_nonzero(after)),
                retained_edges=int(np.count_nonzero((before > 0) & (after > 0))),
                changed_raw_entries=int(np.count_nonzero(before != after))))
    strengths = [dict(source_index=int(i), body_id=int(conn.body_ids[i]), type=str(conn.types[i]),
        raw_out_before=float(old[i].sum()), raw_out_after=float(syn[i].sum()),
        raw_out_change=float(syn[i].sum() - old[i].sum()),
        effective_abs_out_before=float(np.abs(original.W_rel[i]).sum() * 20),
        effective_abs_out_after=float(np.abs(conn.W_rel[i]).sum() * 20)) for i in core]
    summary = dict(seed=seed, buckets=len(members), successful_swaps=successes, attempted_swaps=attempts,
        successful_target=89100, candidate_limit=891000,
        original_edge_retention=float(np.count_nonzero((old[mask] > 0) & (syn[mask] > 0)) / 8910),
        changed_raw_entries=int(np.count_nonzero(old != syn)),
        changed_effective_entries=int(np.count_nonzero(original.W_rel != conn.W_rel)), checks=checks)
    return conn, summary, blocks, strengths


def reuse_O(out):
    records = [dict(r, branch_origin="reused_reference") for r in read_csv(REFERENCE / "branches.csv") if r["config"] == "O"]
    ids = {r["branch_id"] for r in records}
    old_samples = read_csv(REFERENCE / "samples.csv")
    selected = [i for i, s in enumerate(old_samples) if s["branch_id"] in ids]
    samples = [dict(old_samples[i], row=n) for n, i in enumerate(selected)]
    with np.load(REFERENCE / "features.npz") as saved:
        values = {key: list(saved[key][selected]) for key in saved.files}
    activity_rows = [dict(r) for r in read_csv(REFERENCE / "activity.csv") if r["branch_id"] in ids]
    prefixes = {r["prefix_id"] for r in records}
    cue_rows = [dict(r) for r in read_csv(REFERENCE / "cue_activity.csv") if r["prefix_id"] in prefixes]
    assert len(records) == 48 and len(samples) == 240
    for name in ("graph_O.npz", "probe_O_H.npz", "probe_O_D.npz", "nodes.csv", "feature_catalog.json",
                 "input_mapping.csv", "input_conditions.csv", "cue_inputs.npz", "delay_inputs.npz"):
        shutil.copyfile(REFERENCE / name, out / name)
    write_json(out / "reference_reuse.json", dict(source=str(REFERENCE.relative_to(ROOT)),
        branches=48, sample_rows=240, probes=["O_H", "O_D"], new_model_advances=0, new_O_solves=0,
        policy="O arrays and coefficients reused verbatim; new branches use W-prefixed IDs"))
    return records, samples, values, activity_rows, cue_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    protocol = dict(plan="docs/malecns_q2_cx_weight_plan.md", reference=str(REFERENCE.relative_to(ROOT)),
        date="2026-10-27", seeds=[3101, 3102, 3103], configurations=["W1", "W2", "W3"],
        planned_new_branches=144, branch_limit=148, new_cue_prefixes=144, new_delays=144,
        new_warmups=3, new_probes=6, reused_O_branches=48, reused_O_probes=2, robot_runs=0,
        successful_swaps_target=89100, candidate_limit=891000,
        bucket="source type/sign, target type, exact raw count", weights="equal on both swapped edges",
        input="saved Q2-CX cue_inputs external and delay_inputs, no phase reconstruction",
        dynamics="frozen Q2-CX LIF/CSR/C++; gain20 norm_k2 bg_noise0, two 50ms stages",
        readout="H primary; D secondary; original 0s-fit scale, 0.01 quantization and pooled ridge",
        not_preserved="per-source normalized effective output strength; laterality/columns/reciprocity/long loops",
        stop="one three-graph batch; no new structure or robot")
    write_json(out / "protocol.json", protocol)
    (out / "protocol.md").write_text("# Frozen Q2-CX-W protocol\n\nSee protocol.json and source/docs/malecns_q2_cx_weight_plan.md. Written before graph generation.\n144 new branches, limit148; 144 prefixes/delays; three warmups; six new H/D solves. O reference is reused, not rerun/refitted.\n", encoding="utf-8")
    for relative in ("analysis/history_q2_cx_weight_run.py", "analysis/history_q2_cx_weight_analyze.py",
        "analysis/history_q2_cx_run.py", "analysis/history_q2_cx_analyze.py", "analysis/history_q1_run.py",
        "analysis/history_q1_analyze.py", "neural/connectome_net.py", "neural/circuit_io.py",
        "neural/network_factory.py", "neural/lif_backend.py", "neural/lif_cpp.py", "neural/lif_kernel.cc",
        "neural/_lif_kernel.so", "neural/rate_net.py", "neural/online_learning.py", "docs/malecns_q2_cx_weight_plan.md"):
        target = out / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    records, samples, values, activity_rows, cue_rows = reuse_O(out)
    original = Connectome(mode="original")
    core = original.of_type(*CORE_TYPES)
    groups = dict(C=core, H=core[original.types[core] != "EPG"], E=original.of_type("EPG"),
                  D=np.flatnonzero(np.char.startswith(original.types, "DN")))
    assert tuple(len(groups[k]) for k in ("C", "H", "E", "D")) == (148, 102, 46, 18)
    with np.load(out / "graph_O.npz") as ref:
        pre, post = np.nonzero(original.syn)
        assert np.array_equal(ref["body_id"], original.body_ids)
        assert all(np.array_equal(ref[k], v) for k, v in (("pre", pre), ("post", post),
            ("raw_count", original.syn[pre, post]), ("effective_weight", (original.W_rel * 20).astype(float)[pre, post])))
    with np.load(out / "cue_inputs.npz") as saved:
        cues = saved["external"].copy()
    with np.load(out / "delay_inputs.npz") as saved:
        background = (saved["stage1"].copy(), saved["stage2"].copy())
    for a in (cues, *background):
        a.flags.writeable = False
    conditions = read_csv(out / "input_conditions.csv")
    assert cues.shape == (24, 2, 2, original.n) and len(conditions) == 24
    counts = dict(branches_started=0, branches_completed=0, cue_prefixes_started=0, cue_prefixes_completed=0,
        delays_started=0, delays_completed=0, warmups_started=0, warmups_completed=0,
        new_probe_solves=0, robot_runs=0, reused_reference_branches=48, reused_reference_probes=2)
    validation = dict(original_graph_matches_saved_reference=True, frozen_input_arrays_loaded=True,
        labels_excluded="input selected only by condition/direction; feature extraction uses group indices",
        reuse_counted_separately=True)
    checks = {}
    def event(kind, **fields):
        with (out / "execution_ledger.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(event=kind, **fields)) + "\n")
    def sample(net, record, t):
        samples.append(dict(row=len(samples), branch_id=record["branch_id"], delay_s=t))
        for key, value in features(net, groups).items():
            values[key].append(value)
        for group, summary in activity(net, groups).items():
            activity_rows.append(dict(branch_id=record["branch_id"], delay_s=t, group=group, **summary))
    def save():
        for name, rows in (("branches", records), ("samples", samples), ("activity", activity_rows), ("cue_activity", cue_rows)):
            write_csv(out / f"{name}.csv", rows)
        np.savez_compressed(out / "features.npz", **{k: np.stack(v) for k, v in values.items()})
        write_json(out / "execution_counts.json", counts)
        write_json(out / "validation.json", validation)
    event("reference_reused", branches=48, sample_rows=240, probes=2, new_advances=0)
    for number, seed in enumerate((3101, 3102, 3103), 1):
        name = f"W{number}"
        conn, summary, blocks, strengths = rewire_equal_counts(original, core, seed)
        checks[name] = summary
        write_json(out / "graph_checks.json", checks)
        write_csv(out / f"type_blocks_{name}.csv", blocks)
        write_csv(out / f"source_strength_{name}.csv", strengths)
        print(f"{name}: {summary['successful_swaps']}/{summary['attempted_swaps']} swaps; retention {summary['original_edge_retention']:.4f}", flush=True)
        event("warmup_started", config=name)
        counts["warmups_started"] += 1
        base = make_network(conn, model="lif", matrix_mode="csr", lif_engine="cpp", gain=20.0, norm_k=2.0, bg_noise=0.0)
        save_graph(out, name, conn, base.W, core)
        u, v = np.nonzero(conn.syn[np.ix_(core, core)])
        write_csv(out / f"core_edges_{name}.csv", [dict(pre_index=int(core[i]), post_index=int(core[j]),
            raw_count=float(conn.syn[core[i], core[j]])) for i, j in zip(u, v)])
        for _ in range(20):
            advance(base, background)
        counts["warmups_completed"] += 1
        event("warmup_completed", config=name, model_s=2.0)
        validation[name + "_warmup_end"] = activity(base, groups)
        for c_index, condition in enumerate(conditions):
            nets = [branch(base), branch(base)]
            if c_index == 0:
                assert all(np.array_equal(getattr(nets[0], k), getattr(nets[1], k)) and
                    not np.shares_memory(getattr(nets[0], k), getattr(nets[1], k)) for k in STATES)
            for h, (history, order) in enumerate((("plus_minus", (0, 1)), ("minus_plus", (1, 0)))):
                assert counts["branches_started"] < 148
                counts["branches_started"] += 1
                bid, prefix = f"{name}_B{c_index*2+h+1:03d}", f"{name}_P{c_index*2+h+1:03d}"
                record = dict(branch_id=bid, config=name, prefix_id=prefix,
                    pair_id=f"{condition['split']}_{condition['theta_deg']}_{condition['amplitude']}",
                    split=condition["split"], theta_deg=condition["theta_deg"], amplitude=condition["amplitude"],
                    history=history, label=-1 if h == 0 else 1, branch_origin="new")
                records.append(record)
                event("branch_started", branch_id=bid, config=name)
                counts["cue_prefixes_started"] += 1
                event("cue_prefix_started", prefix_id=prefix, config=name)
                net = nets[h]
                for cue_number, direction in enumerate(order, 1):
                    for _ in range(4):
                        advance(net, cues[c_index, direction])
                    for group, summary in activity(net, groups).items():
                        cue_rows.append(dict(prefix_id=prefix, cue=cue_number, group=group, **summary))
                counts["cue_prefixes_completed"] += 1
                event("cue_prefix_completed", prefix_id=prefix, model_s=0.8)
                sample(net, record, 0.0)
                counts["delays_started"] += 1
                event("delay_started", branch_id=bid)
                for cycle in range(1, 31):
                    advance(net, background)
                    if cycle in (1, 3, 10, 30):
                        sample(net, record, cycle / 10)
                counts["delays_completed"] += 1
                counts["branches_completed"] += 1
                event("branch_completed", branch_id=bid, delay_model_s=3.0)
            print(f"{counts['branches_completed']}/144 new branches: {name} {record['pair_id']}", flush=True)
        save()
    assert counts["branches_completed"] == 144 and counts["cue_prefixes_completed"] == 144
    assert counts["warmups_completed"] == 3 and len(samples) == 960
    validation["first_condition_state_independence_each_graph"] = True
    save()
    write_json(out / "run_status.json", dict(stage="simulation_complete", new_configurations=["W1", "W2", "W3"],
        reference="O reused", expected_new_probes=6, robot_runs=0))


if __name__ == "__main__":
    main()
