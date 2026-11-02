"""Frozen T1F sensory degradation, graph interventions, and one add-back."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import time
from zoneinfo import ZoneInfo

# Independent scalar RateNetwork trials; avoid BLAS thread multiplication.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, breadth_first_order

from history_q1_run import ROOT, Connectome, write_json, write_csv
from capacity_v1_run import make_catalog, make_model, normalize
from capacity_v1_tasks import PORTS, scenes, perturb
from pfl3_discovery_run import load_saved_graph

PRIOR = ROOT / "results/malecns_history_v1/capacity_v1_20261027_01"
CONDITIONS = ("clean", "drop20", "drop40", "drop60", "drop80",
              "LC4_off", "LPLC2_off", "left_off", "right_off")
DROPOUT = np.array([0., .2, .4, .6, .8])


def reach(adjacency, roots, hops=None):
    """Directed reachability; finite hops only for M1 modality convergence."""
    found = np.zeros(adjacency.shape[0], dtype=bool)
    found[roots] = True
    if hops is None:
        for root in roots:
            found[breadth_first_order(adjacency, int(root), directed=True,
                                      return_predecessors=False)] = True
    else:
        for _ in range(hops):
            found |= np.asarray(adjacency.T @ found.astype(np.int32)).ravel() > 0
    return found


def extract_motifs(conn, catalog, weight):
    pre, post = np.nonzero(weight)
    adjacency = csr_matrix((np.ones(len(pre), dtype=np.int32), (pre, post)), shape=weight.shape)
    forward = reach(adjacency, catalog["input_indices"])
    backward = reach(adjacency.T.tocsr(), catalog["dn"])
    corridor = forward & backward
    corridor_edge = corridor[pre] & corridor[post]
    direct = np.isin(pre, catalog["input_indices"]) & np.isin(post, catalog["dn"])
    lc4 = reach(adjacency, np.concatenate(catalog["ports"][:2]), 3)
    lplc2 = reach(adjacency, np.concatenate(catalog["ports"][2:]), 3)
    convergence = corridor & lc4 & lplc2
    convergence[np.r_[catalog["input_indices"], catalog["dn"]]] = False
    induced = adjacency.multiply(corridor[:, None]).multiply(corridor[None, :]).tocsr()
    _, labels = connected_components(induced, directed=True, connection="strong")
    sizes = np.bincount(labels)
    masks = dict(M1=corridor_edge & convergence[post],
                 M2=corridor_edge & ~direct,
                 M3=corridor_edge & (labels[pre] == labels[post]) & (sizes[labels[pre]] > 1))
    known = np.isin(conn.sides, ["L", "R"])
    if np.all(known[catalog["input_indices"]]) and np.all(known[catalog["dn"]]):
        masks["M4"] = corridor_edge & known[pre] & known[post] & (conn.sides[pre] != conn.sides[post])
    definitions = dict(
        M1="Incoming corridor edges to noninput/non-DNp01 nodes reachable from both modalities within <=3 directed hops. All incoming corridor edges of these shared nodes are removed.",
        M2="All directed corridor edges except LC4/LPLC2 -> DNp01 direct edges. Corridor is full directed input reachability intersect reverse DNp01 reachability; includes recurrent walks.",
        M3="Edges within a strongly connected component with >1 node in the induced directed corridor.",
        M4="Corridor edges with explicit somaSide L->R or R->L. Unknown sides excluded; no inferred labels.")
    catalog_out = dict(corridor_nodes=np.flatnonzero(corridor).tolist(),
        corridor_edges=int(corridor_edge.sum()), direct_edges=int(direct.sum()),
        M1_hops=3, M1_convergence_nodes=np.flatnonzero(convergence).tolist(),
        side_label_source="existing Connectome.sides = neuron somaSide", unknown_side_nodes=int((~known).sum()),
        masks_file="motif_edges.npz", motifs={}, overlap_edges={})
    arrays = dict(pre=pre, post=post)
    for name, mask in masks.items():
        arrays[name] = mask
        catalog_out["motifs"][name] = dict(definition=definitions[name], edges=int(mask.sum()),
            nodes=np.unique(np.r_[pre[mask], post[mask]]).tolist())
    for a in masks:
        catalog_out["overlap_edges"][a] = {b: int(np.count_nonzero(masks[a] & masks[b])) for b in masks}
    return masks, arrays, catalog_out


def matched_rewire(conn, weight, seed):
    """Fixed-budget type/sign block double-edge swaps; target-associated weights."""
    rng = np.random.default_rng(seed)
    pre, post = np.nonzero(weight)
    pre, post = pre.copy(), post.copy()
    original_pre = pre.copy()
    values = weight[pre, post].copy()
    raw = conn.syn[pre, post].copy()
    occupied = weight != 0
    groups = {}
    for i, (a, b) in enumerate(zip(pre, post)):
        if a != b:  # Freeze original self loops and reject new ones.
            key = (str(conn.types[a]), float(conn.sign[a]), str(conn.types[b]))
            groups.setdefault(key, []).append(i)
    attempts, accepted = 0, 0
    for key, entries in sorted(groups.items()):
        indices = np.asarray(entries)
        if len(indices) < 2:
            continue
        proposals = rng.integers(0, len(indices), size=(20 * len(indices), 2))
        for ia, ib in proposals:
            e, f = indices[ia], indices[ib]
            a, b, c, d = pre[e], post[e], pre[f], post[f]
            attempts += 1
            if a == c or b == d or c == b or a == d or occupied[c, b] or occupied[a, d]:
                continue
            occupied[a, b] = occupied[c, d] = False
            occupied[c, b] = occupied[a, d] = True
            pre[e], pre[f] = c, a
            accepted += 1
    rewired = np.zeros_like(weight)
    rewired[pre, post] = values
    raw_rewired = np.zeros_like(conn.syn)
    raw_rewired[pre, post] = raw
    original_edges = weight != 0
    checks = dict(nodes_preserved=True,
        in_degree_preserved=bool(np.array_equal(occupied.sum(0), original_edges.sum(0))),
        out_degree_preserved=bool(np.array_equal(occupied.sum(1), original_edges.sum(1))),
        source_type_preserved=bool(np.array_equal(conn.types[pre], conn.types[original_pre])),
        source_sign_preserved=bool(np.array_equal(conn.sign[pre], conn.sign[original_pre])),
        effective_weight_multiset_preserved=bool(np.array_equal(np.sort(rewired[occupied]), np.sort(values))),
        raw_count_multiset_preserved=bool(np.array_equal(np.sort(raw_rewired[occupied]), np.sort(raw))),
        incoming_strength_preserved=bool(np.allclose(np.abs(rewired).sum(0), np.abs(weight).sum(0), rtol=1e-6)),
        self_edges_preserved=bool(np.array_equal(rewired.diagonal(), weight.diagonal())))
    assert all(checks.values()), checks
    return rewired, dict(seed=seed, attempts=attempts, accepted_swaps=accepted,
        original_edge_retention=float(np.count_nonzero(occupied & original_edges) / len(pre)),
        changed_weight_entries=int(np.count_nonzero(rewired != weight)), checks=checks), (pre, post, raw, values)


def freeze_inputs(out, catalog):
    records, profiles = scenes("T1F", 256, 2026102701, "holdout")
    x = np.stack([perturb(p, r, "clean", catalog["port_sizes"]) for r, p in zip(records, profiles)])
    write_json(out / "trial_records.json", records)
    amplitude = np.repeat([54, 54, 54, 54], catalog["port_sizes"]).astype(np.float32)
    np.savez_compressed(out / "base_trials.npz", normalized=x, external=x * amplitude,
        input_indices=catalog["input_indices"], port_sizes=catalog["port_sizes"],
        labels=np.array([r["label"] for r in records]), units=np.array([r["unit"] for r in records]))
    masks = np.ones((len(CONDITIONS), 256, x.shape[-1]), dtype=bool)
    cuts = np.r_[0, np.cumsum(catalog["port_sizes"])]
    counts = []
    for unit in range(128):
        rng = np.random.default_rng(2026102800 + unit)
        permutations = [rng.permutation(n) for n in catalog["port_sizes"]]
        for j, fraction in enumerate(DROPOUT[1:], 1):
            for p, n in enumerate(catalog["port_sizes"]):
                lost = int(round(fraction * n))
                columns = cuts[p] + permutations[p][:lost]
                masks[j, 2 * unit:2 * unit + 2, columns] = False
                if unit == 0:
                    counts.append(dict(condition=CONDITIONS[j], port=PORTS[p], neurons=n,
                                       disabled=lost, realized_fraction=lost / n))
    masks[5, :, :cuts[2]] = False
    masks[6, :, cuts[2]:] = False
    for p in (0, 2):
        masks[7, :, cuts[p]:cuts[p + 1]] = False
    for p in (1, 3):
        masks[8, :, cuts[p]:cuts[p + 1]] = False
    np.savez_compressed(out / "degradation_masks.npz", keep=masks, conditions=np.array(CONDITIONS),
        dropout_fractions=DROPOUT, input_indices=catalog["input_indices"])
    write_csv(out / "mask_counts.csv", counts)
    assert np.array_equal(x[1::2], np.repeat(np.stack(profiles)[::2, :, [1, 0, 3, 2]],
                                                               catalog["port_sizes"], axis=2))
    assert np.array_equal(masks[:, ::2], masks[:, 1::2])


def run_model(out_string, name):
    """Use the current scalar RateNetwork step, frozen dynamics, and fixed readout."""
    out = Path(out_string)
    conn, _ = load_saved_graph(Connectome(mode="original"), out / "graph_O.npz")
    cat = make_catalog(conn)
    net = make_model(conn, cat, "O")
    with np.load(out / "effective_matrices.npz") as data:
        weight = data[name] if name in data.files else None
    if weight is None:
        with np.load(out / "addback_matrix.npz") as data:
            weight = data[name]
    net.W = weight.copy()
    net._csr = csr_matrix(net.W.T)
    with np.load(out / "base_trials.npz") as data:
        external_input = data["external"]
    with np.load(out / "degradation_masks.npz") as data:
        masks = data["keep"]
    records = json.loads((out / "trial_records.json").read_text())
    calibrations = json.loads((out / "output_calibration.json").read_text())
    calibration = calibrations["FF" if name.startswith("FF") else "O"]
    trace = np.empty((len(CONDITIONS), len(records), 200, 2), dtype=np.float32)
    external = np.zeros(net.n, dtype=np.float32)
    rows = []
    started = time.perf_counter()
    for ci, condition in enumerate(CONDITIONS):
        for i, record in enumerate(records):
            net.reset()
            stimulus = external_input[i] * masks[ci, i]
            for t, value in enumerate(stimulus):
                external[cat["input_indices"]] = value
                net.step(external)
                trace[ci, i, t] = net.r[cat["dn"]]
            dn = normalize(trace[ci, i, record["read_index"]], calibration)
            score = float(dn[1] - dn[0])
            decision = 1 if score >= .05 else -1 if score <= -.05 else 0
            rows.append(dict(model=name, condition=condition, scene=i, unit=record["unit"],
                label=record["label"], conflict=record["conflict"], reliable_stream=record["reliable_stream"],
                z=record["z"], score=score, decision=decision, abstain=int(decision == 0),
                success=int(decision == record["label"])))
        print(f"{name}: {condition} complete ({time.perf_counter() - started:.1f}s)", flush=True)
    assert np.isfinite(trace).all()
    np.savez_compressed(out / "traces" / (name + ".npz"), dn=trace, conditions=np.array(CONDITIONS))
    write_csv(out / "scores" / (name + ".csv"), rows)
    return dict(model=name, trials=len(rows), model_seconds=float(len(rows)), wall_seconds=time.perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for directory in ("source/analysis", "source/neural", "traces", "scores", "rewired_graphs"):
        (out / directory).mkdir(parents=True)
    started = time.perf_counter()
    protocol = dict(created_taipei=datetime.now(ZoneInfo("Asia/Taipei")).isoformat(),
        question="T1F graceful degradation and topology-defined structural causes",
        prior_reference=str(PRIOR.relative_to(ROOT)), count_trials=256, independent_mirror_pairs=128,
        scene_seed=2026102701, mask_seed="2026102800 + mirror_pair_unit", rewire_seeds=list(range(2026102901, 2026102909)),
        model="current RateNetwork", matrix="csr, same as V1", gain=20, tau_s=.05, r_max=80,
        norm_k=2, dt_s=.005, amplitudes=[54, 54], state_initialization="zero every trial",
        read_index=159, decision="normalized DNp01 R-L >=.05 => +1; <=-.05 => -1; otherwise abstain/failure",
        output_calibration="Frozen V1 O for O/rewires/ablations; frozen V1 FF for FF/addback. No new calibration.",
        conditions=list(CONDITIONS), dropout_fractions=DROPOUT.tolist(),
        masks="Whole trial external-input shutdown, each port round(d*n); nested within pair; shared across both mirror trials and all models. Membrane/rate state is not clamped.",
        auc="Trapezoidal integral of S(d) at d=[0,.2,.4,.6,.8] using x=d/.8; raw success AUC_deg. Retention AUC is separately labelled.",
        motif_definitions="Graph-only, fixed before simulation; M1 <=3 hops; M2 full directed corridor non-direct edges; M3 nontrivial SCC; M4 explicit somaSide",
        ablation="Remove motif edges only, keep all remaining effective weights, dynamics, masks, initialization and readout unchanged",
        addback_selection="Exactly one motif maximizing AUC_deg(O)-AUC_deg(O-minus-M); ties use M1,M2,M3,M4 order. No combination search.",
        rewire="20 proposals per eligible nonself edge in source-type/source-sign/target-type blocks; swap sources, keep targets and their original raw/effective weights. Freeze self edges; reject parallel edges/new self edges. No task-based selection.",
        rewire_limits="Outgoing weight strengths and somaSide mixing are not constrained. Type constraints can restrict mixing; all 8 graphs reported.",
        uncertainty="2000 paired mirror-unit bootstrap resamples, seed 2026103001; exploratory 95% intervals, no multiplicity-adjusted or population-of-graphs claim",
        scope="Only requested T1F conditions; no fitting, calibration, extra tasks, tuning, probes or robots")
    write_json(out / "protocol.json", protocol)
    for name in ("analysis/degradation_run.py", "analysis/degradation_analyze.py", "analysis/capacity_v1_tasks.py",
                 "analysis/capacity_v1_run.py", "neural/rate_net.py", "neural/network_factory.py"):
        shutil.copyfile(ROOT / name, out / "source" / name)
    shutil.copyfile(PRIOR / "graph_O.npz", out / "graph_O.npz")
    shutil.copyfile(PRIOR / "output_calibration.json", out / "output_calibration.json")
    shutil.copyfile(PRIOR / "input_scales.json", out / "input_scales.json")
    conn, expected = load_saved_graph(Connectome(mode="original"), out / "graph_O.npz")
    cat = make_catalog(conn)
    original = make_model(conn, cat, "O").W.copy()
    ff = make_model(conn, cat, "FF").W.copy()
    assert np.array_equal(original, expected)
    write_json(out / "catalog.json", dict(port_names=list(PORTS), port_sizes=cat["port_sizes"],
        input_indices=cat["input_indices"].tolist(), DNp01_indices=cat["dn"].tolist(),
        body_ids=list(map(int, conn.body_ids)), types=conn.types.tolist(), sides=conn.sides.tolist(), signs=conn.sign.tolist()))
    freeze_inputs(out, cat)
    masks, arrays, motif_catalog = extract_motifs(conn, cat, original)
    write_json(out / "motif_catalog.json", motif_catalog)
    np.savez_compressed(out / "motif_edges.npz", **arrays)
    matrices = dict(O=original, FF=ff)
    rewires = []
    for i, seed in enumerate(protocol["rewire_seeds"], 1):
        name = f"R{i}"
        weight, description, edges = matched_rewire(conn, original, seed)
        matrices[name] = weight
        rewires.append(dict(model=name, **description))
        np.savez_compressed(out / "rewired_graphs" / (name + ".npz"), pre=edges[0], post=edges[1],
                            raw_count=edges[2], effective_weight=edges[3])
        print(f"Frozen {name}: retained edges={description['original_edge_retention']:.3f}", flush=True)
    write_json(out / "rewire_catalog.json", dict(method=protocol["rewire"], limits=protocol["rewire_limits"], networks=rewires))
    for name, mask in masks.items():
        weight = original.copy()
        weight[arrays["pre"][mask], arrays["post"][mask]] = 0
        matrices["O-minus-" + name] = weight
    np.savez_compressed(out / "effective_matrices.npz", **matrices)
    write_json(out / "validation.json", dict(original_effective_matrix_matches_V1=True,
        exact_mirror_inputs=True, shared_pair_masks=True, FF_direct_edges_preserved=True,
        all_rewire_constraints_passed=True, source_dependency_reference="Current neural/connectome_net.py and analysis/pfl3_discovery_run.py; source graph copied from V1"))
    completed = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(run_model, str(out), name): name for name in matrices}
        for future in as_completed(futures):
            completed.append(future.result())
            write_json(out / "execution_counts.json", dict(completed=completed, phase="main_and_ablations"))
    import csv
    aucs = {}
    for name in matrices:
        with (out / "scores" / (name + ".csv")).open() as stream:
            rows = list(csv.DictReader(stream))
        curve = [np.mean([int(r["success"]) for r in rows if r["condition"] == c]) for c in CONDITIONS[:5]]
        aucs[name] = float(np.trapz(curve, DROPOUT / .8))
    selected = max(masks, key=lambda m: aucs["O"] - aucs["O-minus-" + m])
    mask = masks[selected]
    addback = ff.copy()
    addback[arrays["pre"][mask], arrays["post"][mask]] = original[arrays["pre"][mask], arrays["post"][mask]]
    add_name = "FF-plus-" + selected
    write_json(out / "addback_selection.json", dict(selected_motif=selected, selection_rule=protocol["addback_selection"],
        AUC_deg=aucs, deletion_losses={m: aucs["O"] - aucs["O-minus-" + m] for m in masks},
        addback_model=add_name, added_edges=int(np.count_nonzero((addback != 0) & (ff == 0)))))
    np.savez_compressed(out / "addback_matrix.npz", **{add_name: addback})
    print(f"One add-back selected: {selected}", flush=True)
    completed.append(run_model(str(out), add_name))
    write_json(out / "execution_counts.json", dict(completed=completed, phase="complete",
        trials=sum(r["trials"] for r in completed), networks=len(completed),
        model_seconds=sum(r["model_seconds"] for r in completed), robot_runs=0))
    write_json(out / "run_status.json", dict(status="simulation_complete", wall_seconds=time.perf_counter() - started))
    from degradation_analyze import analyze
    analyze(out)


if __name__ == "__main__":
    main()
