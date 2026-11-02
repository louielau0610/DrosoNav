"""Fixed S08/Q2-CX direction-history experiment, with the prescribed O-first gate."""
import argparse
import copy
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.sparse import csr_matrix

from history_q1_run import (ROOT, STATES, DELAYS, Connectome, CircuitIO, make_network,
                            branch, advance, write_csv, write_json)
from history_q1_analyze import transform

CORE_TYPES = ("EPG", "PEN_a(PEN1)", "PEN_b(PEN2)", "PEG", "Delta7")
CHANNELS = ("v", "I", "a")


def direction_inputs(io, heading_deg=None, amplitude=0.0):
    first = io.external_input(heading=np.deg2rad(heading_deg or 0.0), goal=0.0,
                              heading_drive=60.0 * amplitude if heading_deg is not None else 0.0,
                              goal_drive=0.0)
    second = first.copy()
    second[io.pfl3] += (8.0 * np.clip(np.cos(io.pfl3_phase), 0.0, 1.0)).astype(np.float32)
    return first, second


def features(net, groups):
    result = {name: np.concatenate([getattr(net, channel)[idx] for channel in CHANNELS])
              for name, idx in groups.items() if name != "C"}
    result["E_rho"] = net.rho[groups["E"]].copy()
    result["H_observer"] = np.concatenate([getattr(net, ch)[groups["H"]]
                                           for ch in ("v_observer", "I_readout")])
    return result


def activity(net, groups):
    return {name: dict(rho_mean_hz=float(net.rho[idx].mean()), rho_min_hz=float(net.rho[idx].min()),
                       rho_max_hz=float(net.rho[idx].max()), voltage_mean=float(net.v[idx].mean()),
                       adaptation_mean=float(net.a[idx].mean()))
            for name, idx in groups.items() if name != "C"}


def save_graph(out, name, conn, effective, core):
    pre, post = np.nonzero(conn.syn)
    np.savez_compressed(out / f"graph_{name}.npz", pre=pre, post=post,
                        raw_count=conn.syn[pre, post], effective_weight=effective[pre, post],
                        body_id=np.array(conn.body_ids), type=conn.types, side=conn.sides, sign=conn.sign)
    if name.startswith("R"):
        u, v = np.nonzero(conn.syn[np.ix_(core, core)])
        write_csv(out / f"core_edges_{name}.csv", [dict(pre_index=int(core[i]), post_index=int(core[j]),
                  raw_count=float(conn.syn[core[i], core[j]])) for i, j in zip(u, v)])


def rewire_core(original, core, seed):
    """Swap source partners within type/sign blocks; weights remain with targets."""
    old = original.syn
    syn = old.copy()
    i, j = np.nonzero(old[np.ix_(core, core)])
    source, target = core[i].copy(), core[j].copy()
    weight = old[source, target].copy()
    assert len(source) == 8910
    keys = sorted(set((str(original.types[u]), float(original.sign[u]), str(original.types[v]))
                      for u, v in zip(source, target)))
    assert len(keys) == 25
    buckets = [np.array([i for i, (u, v) in enumerate(zip(source, target))
                         if (str(original.types[u]), float(original.sign[u]), str(original.types[v])) == key])
               for key in keys]
    probability = np.array([len(b) for b in buckets], dtype=float) / len(source)
    rng = np.random.default_rng(seed)
    successes = attempts = 0
    while successes < 89100 and attempts < 891000:
        attempts += 1
        bucket = buckets[rng.choice(len(buckets), p=probability)]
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
    col = np.abs(conn.W).sum(axis=0)
    conn.W_rel = (conn.W / np.maximum(col, 1e-6)[None, :]).astype(np.float32)
    conn.in_frac = np.clip(syn.sum(axis=0) / conn.post_total, 0, 1).astype(np.float32)
    mask = np.zeros_like(old, dtype=bool)
    mask[np.ix_(core, core)] = True
    type_groups = [original.of_type(t) for t in CORE_TYPES]
    def incoming_sets(matrix, idx, pre=None):
        values = matrix[:, idx] if pre is None else matrix[pre, idx]
        return np.sort(values[values != 0])
    checks = dict(nodes_equal=True, edge_count_equal=np.count_nonzero(old) == np.count_nonzero(syn),
                  all_in_degrees_equal=np.array_equal(np.count_nonzero(old, axis=0), np.count_nonzero(syn, axis=0)),
                  all_out_degrees_equal=np.array_equal(np.count_nonzero(old, axis=1), np.count_nonzero(syn, axis=1)),
                  all_target_raw_weight_sets_equal=all(np.array_equal(incoming_sets(old, j), incoming_sets(syn, j)) for j in range(original.n)),
                  per_target_source_type_weight_sets_equal=all(np.array_equal(incoming_sets(old, j, pre), incoming_sets(syn, j, pre)) for j in core for pre in type_groups),
                  per_source_target_type_counts_equal=all(np.array_equal(np.count_nonzero(old[:, idx], axis=1), np.count_nonzero(syn[:, idx], axis=1)) for idx in type_groups),
                  target_raw_strength_equal=np.array_equal(old.sum(axis=0), syn.sum(axis=0)),
                  target_positive_weight_equal=np.array_equal(np.maximum(original.W, 0).sum(axis=0), np.maximum(conn.W, 0).sum(axis=0)),
                  target_negative_weight_equal=np.array_equal(np.minimum(original.W, 0).sum(axis=0), np.minimum(conn.W, 0).sum(axis=0)),
                  target_normalized_weight_sets_equal=all(np.array_equal(incoming_sets(original.W_rel, j), incoming_sets(conn.W_rel, j)) for j in core),
                  nonintervention_raw_weights_identical=np.array_equal(old[~mask], syn[~mask]),
                  nonintervention_effective_weights_identical=np.array_equal(original.W_rel[~mask], conn.W_rel[~mask]),
                  no_self_edges=not np.any(np.diag(syn)),
                  no_duplicate_internal_pairs=len(set(zip(source.tolist(), target.tolist()))) == 8910)
    assert all(checks.values()), checks
    blocks = []
    for pre_type, sign, post_type in keys:
        pre = original.of_type(pre_type)
        post = original.of_type(post_type)
        before, after = old[np.ix_(pre, post)], syn[np.ix_(pre, post)]
        rel0, rel1 = original.W_rel[np.ix_(pre, post)], conn.W_rel[np.ix_(pre, post)]
        edges = int(np.count_nonzero(before))
        blocks.append(dict(source_type=pre_type, source_sign=sign, target_type=post_type,
                           edges_before=edges, edges_after=int(np.count_nonzero(after)),
                           retained_edges=int(np.count_nonzero((before > 0) & (after > 0))),
                           changed_raw_entries=int(np.count_nonzero(before != after)),
                           changed_effective_entries=int(np.count_nonzero(rel0 != rel1))))
    summary = dict(seed=seed, successful_swaps=successes, attempted_swaps=attempts,
                   successful_target=89100, candidate_limit=891000,
                   original_edge_retention=float(np.count_nonzero((old[mask] > 0) & (syn[mask] > 0)) / 8910),
                   changed_raw_entries=int(np.count_nonzero(old != syn)),
                   changed_effective_entries=int(np.count_nonzero(original.W_rel != conn.W_rel)), checks=checks)
    strengths = [dict(source_index=int(i), type=str(original.types[i]), body_id=int(original.body_ids[i]),
                      raw_out_before=float(old[i].sum()), raw_out_after=float(syn[i].sum()),
                      raw_out_change=float(syn[i].sum() - old[i].sum()),
                      effective_abs_out_before=float(np.abs(original.W_rel[i]).sum() * 20),
                      effective_abs_out_after=float(np.abs(conn.W_rel[i]).sum() * 20)) for i in core]
    return conn, summary, blocks, strengths


def isolate_core(cued, core):
    net = branch(cued)
    net.W = cued.W.copy()
    net.W[:, core] = 0
    net._csr = csr_matrix(net.W.T)
    net._source_matrix = net._csr
    net._source_columns = net._csr.tocsc()
    return net


def continuation_gate(out, records, samples, values):
    lookup = {r["branch_id"]: r for r in records}
    meta = [dict(lookup[s["branch_id"]], delay_s=s["delay_s"]) for s in samples]
    x = np.stack(values["H"])
    ref = x[[r["split"] == "fit" and r["delay_s"] == 0 for r in meta]]
    assert len(ref) == 24
    mean, sd = ref.mean(axis=0), ref.std(axis=0, ddof=0)
    keep = np.any(ref != ref[0], axis=0)
    sd[~keep] = 0
    z = transform(x, mean, sd, keep)
    np.savez_compressed(out / "O_H_gate_scale.npz", mean=mean, sd=sd, keep=keep)
    index = {(r["pair_id"], r["delay_s"], r["label"]): i for i, r in enumerate(meta)}
    rows = []
    for pair in sorted({r["pair_id"] for r in records}):
        for t in DELAYS:
            p, n = index[pair, t, 1], index[pair, t, -1]
            rows.append(dict(pair_id=pair, split=meta[p]["split"], delay_s=t,
                             quantized_distinct=bool(np.any(z[p] != z[n]))))
    write_csv(out / "gate_pairs.csv", rows)
    totals = {str(t): sum(r["quantized_distinct"] for r in rows if r["delay_s"] == t) for t in DELAYS}
    proceed = bool(totals["0.3"] or totals["1.0"])
    result = dict(proceed=proceed, retained_features=int(keep.sum()), pairs_per_time=24,
                  distinct_pairs_all_conditions=totals, no_classifier_fitted=True,
                  rule="continue iff any of all 24 O H pairs differs after fixed quantization at 0.3 or 1 model s",
                  reason="fixed phenomenon present" if proceed else "all 24 pairs identical at both prescribed delays; stop after O")
    write_json(out / "gate.json", result)
    return proceed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    protocol = dict(plan="docs/malecns_q2_cx_plan.md", task="new EPG direction history, not Q1 visual replay",
                    model="lif", matrix="csr", engine="cpp", gain=20.0, norm_k=2.0, bg_noise=0.0,
                    outer_dt_s=0.005, internal_dt_s=0.001, stage_s=0.05, stages=2,
                    warmup_s=2.0, cue_s=[0.4, 0.4], delay_s=3.0, sample_s=list(DELAYS),
                    heading_peak=60.0, amplitudes=[0.6, 1.0], visual_drive=0.0,
                    delay_heading_drive=0.0, stage1_background="all zeros",
                    stage2_background="fixed original PFL3 8*clip(cos(phase),0,1)",
                    fit_theta=list(range(40, 91, 10)), holdout_theta=list(range(45, 96, 10)),
                    label="last +theta = +1; last -theta = -1; analysis only",
                    core_types=list(CORE_TYPES), primary="H: non-EPG core cellwise v/I/a",
                    secondary="D: 18 DN cellwise v/I/a", entry_diagnostic="E: EPG, no classifier",
                    primary_delay_s=0.3, longer_goal_s=1.0, quantization=0.01,
                    scaling="fit-set 0 s only; population SD; exact constant columns excluded",
                    ridge="pooled five fit times; mean squared loss + sum(w*w), intercept unpenalized",
                    seeds=[2101, 2102, 2103], rewire="core internal; source-type/sign and target-type blocks; weights stay with target",
                    swaps_target=89100, candidates_max=891000,
                    full_branches=240, branch_limit=244, full_cue_prefixes=192, full_warmups=4,
                    full_new_probes=10, A_stop_branches=48, A_stop_probes=2, robot_runs=0,
                    gate="after 48 O histories; stop iff all 24 H pairs identical at both 0.3 and 1 s under fixed scale/quantization",
                    L_count="only when delay starts; saved post-cue copies are not executed L branches")
    write_json(out / "protocol.json", protocol)
    (out / "protocol.md").write_text(
        "# Frozen Q2-CX protocol\n\nWritten before the first model advance. Details: protocol.json and source/docs/malecns_q2_cx_plan.md.\n"
        "Direction cues only into EPG; visual input always zero; no EPG drive in the delay. Two 50 ms stages, fixed original PFL3 background in stage two.\n"
        "First run 48 O histories, without fitting a classifier for the gate. Stop if all H pairs are identical at both prescribed delays after fixed quantization.\n"
        "Only after passing: continue L from saved O cue-end full states, then R1/R2/R3. Never rerun O prefixes for L.\n"
        "Ten new H/D probes if full, two if stopped at O. No EPG/filtered probe, policy, parameter scan, robot or other structure.\n", encoding="utf-8")
    for relative in ("analysis/history_q2_cx_run.py", "analysis/history_q2_cx_analyze.py",
                     "analysis/history_q1_run.py", "analysis/history_q1_analyze.py",
                     "neural/connectome_net.py", "neural/circuit_io.py", "neural/network_factory.py",
                     "neural/lif_backend.py", "neural/lif_cpp.py", "neural/lif_kernel.cc", "neural/_lif_kernel.so",
                     "neural/rate_net.py", "neural/online_learning.py", "docs/malecns_q2_cx_plan.md"):
        target = out / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    original = Connectome(mode="original")
    io = CircuitIO(original)
    core = original.of_type(*CORE_TYPES)
    groups = dict(C=core, H=core[original.types[core] != "EPG"], E=io.epg,
                  D=np.flatnonzero(np.char.startswith(original.types, "DN")))
    assert tuple(len(groups[k]) for k in ("C", "H", "E", "D")) == (148, 102, 46, 18)
    write_csv(out / "nodes.csv", [dict(index=int(i), body_id=int(original.body_ids[i]),
              type=str(original.types[i]), side=str(original.sides[i]), sign=float(original.sign[i]),
              groups="/".join(k for k, idx in groups.items() if i in idx))
              for i in sorted(set(core.tolist() + groups["D"].tolist()))])
    write_json(out / "feature_catalog.json", dict(indices={k: v.tolist() for k, v in groups.items()},
               native_channels=list(CHANNELS), E_rho="EPG cellwise rho", H_observer=["v_observer", "I_readout"],
               order="channel-major, original node index within group"))
    write_csv(out / "input_mapping.csv", [dict(population=name, index=int(i), phase_rad=float(p))
              for name, idx, phases in (("EPG", io.epg, io.epg_phase), ("PFL3", io.pfl3, io.pfl3_phase))
              for i, p in zip(idx, phases)])
    conditions = [(split, theta, amp) for split, angles in
                  (("fit", protocol["fit_theta"]), ("holdout", protocol["holdout_theta"]))
                  for theta in angles for amp in protocol["amplitudes"]]
    background = direction_inputs(io)
    for value in background:
        value.flags.writeable = False
    np.savez_compressed(out / "delay_inputs.npz", stage1=background[0], stage2=background[1])
    records, samples, activity_rows, cue_rows = [], [], [], []
    values = {key: [] for key in ("H", "D", "E", "E_rho", "H_observer")}
    pending = []
    counts = dict(branches_started=0, branches_completed=0, cue_prefixes_started=0,
                  cue_prefixes_completed=0, delays_started=0, delays_completed=0,
                  warmups_started=0, warmups_completed=0, new_probe_solves=0, robot_runs=0)
    validation = dict(labels_excluded="inputs only io/direction/amplitude; features only network/group indices",
                      fixed_original_mapping=True, no_old_visual_baseline_bridge_required=True)
    def event(kind, **fields):
        with (out / "execution_ledger.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event=kind, **fields)) + "\n")
    def reserve(name, prefix, split, theta, amp, history):
        assert counts["branches_started"] < 244
        counts["branches_started"] += 1
        bid = f"B{counts['branches_started']:03d}"
        record = dict(branch_id=bid, config=name, prefix_id=prefix, pair_id=f"{split}_{theta}_{amp}",
                      split=split, theta_deg=theta, amplitude=amp, history=history,
                      label=-1 if history == "plus_minus" else 1)
        records.append(record)
        event("branch_started", branch_id=bid, config=name, prefix_id=prefix)
        return record
    def sample(net, record, t):
        samples.append(dict(row=len(samples), branch_id=record["branch_id"], delay_s=t))
        for key, value in features(net, groups).items():
            values[key].append(value)
        for group, summary in activity(net, groups).items():
            activity_rows.append(dict(branch_id=record["branch_id"], delay_s=t, group=group, **summary))
    def delay_run(net, record):
        event("delay_started", branch_id=record["branch_id"])
        counts["delays_started"] += 1
        for cycle in range(1, 31):
            advance(net, background)
            if cycle in (1, 3, 10, 30):
                sample(net, record, cycle / 10)
        counts["delays_completed"] += 1
        counts["branches_completed"] += 1
        event("branch_completed", branch_id=record["branch_id"], delay_model_s=3.0)
    def save_completed():
        write_csv(out / "branches.csv", records)
        write_csv(out / "samples.csv", samples)
        write_csv(out / "activity.csv", activity_rows)
        write_csv(out / "cue_activity.csv", cue_rows)
        np.savez_compressed(out / "features.npz", **{key: np.stack(v) for key, v in values.items()})
        validation["counts"] = counts
        write_json(out / "validation.json", validation)
        write_json(out / "execution_counts.json", counts)
    def run_graph(name, conn, retain=False):
        event("warmup_started", config=name)
        counts["warmups_started"] += 1
        base = make_network(conn, model="lif", matrix_mode="csr", lif_engine="cpp",
                            gain=20.0, norm_k=2.0, bg_noise=0.0)
        save_graph(out, name, conn, base.W, core)
        if name == "O":
            audit = []
            cue_vectors, cue_currents = [], []
            for split, theta, amp in conditions:
                left, right = direction_inputs(io, theta, amp), direction_inputs(io, -theta, amp)
                assert all(np.array_equal(l.astype(float) + r, r.astype(float) + l) for l, r in zip(left, right))
                currents = [[base._ext_current(x) for x in pair] for pair in (left, right)]
                assert all(np.array_equal(currents[0][s] + currents[1][s], currents[1][s] + currents[0][s]) for s in (0, 1))
                assert all(not np.any(x[groups["H"]]) for pair in (left, right) for x in pair)
                visual = np.concatenate([v[0] for v in io.visual.values()])
                assert all(not np.any(x[visual]) for pair in (left, right) for x in pair)
                cue_vectors.append([left, right])
                cue_currents.append(currents)
                audit.append(dict(split=split, theta_deg=theta, amplitude=amp, raw_and_transformed_totals_equal=True))
            assert not np.any(background[0]) and all(not np.any(x[io.epg]) for x in background)
            assert all(not np.any(x[np.concatenate(list(v[0] for v in io.visual.values()))]) for x in background)
            np.savez_compressed(out / "cue_inputs.npz", external=np.array(cue_vectors), transformed=np.array(cue_currents))
            write_csv(out / "input_conditions.csv", [dict(input_index=i, split=s, theta_deg=t, amplitude=a)
                      for i, (s, t, a) in enumerate(conditions)])
            validation["input_audit"] = audit
            validation["delay_epg_zero_stage1_zero_shared_vectors"] = True
        for _ in range(20):
            advance(base, background)
        counts["warmups_completed"] += 1
        event("warmup_completed", config=name, model_s=2.0)
        validation[name + "_warmup_end"] = activity(base, groups)
        for condition_index, (split, theta, amp) in enumerate(conditions):
            nets = [branch(base), branch(base)]
            if condition_index == 0:
                assert all(np.array_equal(getattr(nets[0], k), getattr(nets[1], k)) and
                           not np.shares_memory(getattr(nets[0], k), getattr(nets[1], k)) for k in STATES)
            for h_index, (history, angles) in enumerate((("plus_minus", (theta, -theta)), ("minus_plus", (-theta, theta)))):
                prefix = f"P{counts['cue_prefixes_started'] + 1:03d}"
                record = reserve(name, prefix, split, theta, amp, history)
                event("cue_prefix_started", prefix_id=prefix, config=name)
                counts["cue_prefixes_started"] += 1
                net = nets[h_index]
                for cue_number, angle in enumerate(angles, 1):
                    cue = direction_inputs(io, angle, amp)
                    for _ in range(4):
                        advance(net, cue)
                    for group, summary in activity(net, groups).items():
                        cue_rows.append(dict(prefix_id=prefix, cue=cue_number, group=group, **summary))
                counts["cue_prefixes_completed"] += 1
                event("cue_prefix_completed", prefix_id=prefix, cue_model_s=0.8)
                sample(net, record, 0.0)
                if retain:
                    clone = branch(net)
                    pending.append((record, clone))
                    if condition_index == 0 and h_index == 0:
                        assert all(np.array_equal(getattr(net, k), getattr(clone, k)) and
                                   not np.shares_memory(getattr(net, k), getattr(clone, k)) for k in STATES)
                        original_clone = {k: getattr(clone, k).copy() for k in STATES}
                        validation["first_O_pending_clone"] = dict(nine_states_equal_independent=True,
                            rate_alias_correct=clone.rate is clone.r,
                            epg_adaptation_change_max=float(np.max(np.abs(net.a[groups["E"]] - base.a[groups["E"]]))))
                delay_run(net, record)
                if retain and condition_index == 0 and h_index == 0:
                    assert all(np.array_equal(getattr(clone, k), original_clone[k]) for k in STATES)
                    validation["first_O_pending_clone"]["O_delay_did_not_modify_clone"] = True
            print(f"{counts['branches_completed']} completed: {name} {split}_{theta}_{amp}", flush=True)
    run_graph("O", original, retain=True)
    proceed = continuation_gate(out, records, samples, values)
    event("O_gate", proceed=proceed)
    print(f"O fixed quantization gate: {'continue' if proceed else 'STOP after O'}", flush=True)
    save_completed()
    if proceed:
        for number, (source_record, cued) in enumerate(pending):
            record = reserve("L", source_record["prefix_id"], source_record["split"], source_record["theta_deg"],
                             source_record["amplitude"], source_record["history"])
            net = isolate_core(cued, core)
            if number == 0:
                assert all(np.array_equal(getattr(net, k), getattr(cued, k)) and
                           not np.shares_memory(getattr(net, k), getattr(cued, k)) for k in STATES)
                assert net.rate is net.r and not np.shares_memory(net.W, cued.W)
                assert not np.any(net.W[:, core]) and net._csr[core].nnz == 0
                assert (net._source_columns - net._csr.tocsc()).nnz == 0
                other = np.ones(original.n, dtype=bool)
                other[core] = False
                assert np.array_equal(net.W[:, other], cued.W[:, other])
                assert np.array_equal(cued.W, (original.W_rel * 20.0).astype(np.float64))
                validation["first_L_cut"] = dict(all_core_inputs_dense_csr_cpp_zero=True,
                    O_unchanged=True, noncore_target_weights_unchanged=True, full_states_equal_independent=True)
                save_graph(out, "L", original, net.W, core)
            sample(net, record, 0.0)
            delay_run(net, record)
        pending.clear()
        save_completed()
        graph_checks = {}
        for name, seed in zip(("R1", "R2", "R3"), (2101, 2102, 2103)):
            conn, check, blocks, strengths = rewire_core(original, core, seed)
            graph_checks[name] = check
            write_json(out / "graph_checks.json", graph_checks)
            write_csv(out / f"type_blocks_{name}.csv", blocks)
            write_csv(out / f"source_strength_{name}.csv", strengths)
            print(f"{name}: {check['successful_swaps']}/{check['attempted_swaps']} swaps, retention {check['original_edge_retention']:.3f}", flush=True)
            run_graph(name, conn)
            save_completed()
    pending.clear()
    expected = 240 if proceed else 48
    assert counts["branches_completed"] == expected and len(samples) == expected * 5
    assert counts["cue_prefixes_completed"] == (192 if proceed else 48)
    assert counts["warmups_completed"] == (4 if proceed else 1)
    save_completed()
    write_json(out / "run_status.json", dict(stage="A+B" if proceed else "A stop", configurations=(["O", "L", "R1", "R2", "R3"] if proceed else ["O"]),
               expected_probes=10 if proceed else 2, stopped_per_fixed_gate=not proceed))
    print(f"Saved {expected} actual branches; no robots. Analyze only completed configurations.", flush=True)


if __name__ == "__main__":
    main()
