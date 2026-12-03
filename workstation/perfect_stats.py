"""Validate paired layouts before computing descriptive and inferential statistics."""
from collections import Counter, defaultdict
import re

import numpy as np
from scipy.stats import wilcoxon

from channel_competition.paper_worlds import heldout_suite
from channel_competition.rss_p1_summary import describe, ordered_runs
from workstation.perfect_common import read


def family_name(preset):
    return re.sub(r"_s[0-9]+$", "", preset)


def load_suite(folder, layout_seed, presets, delay=0):
    plan = read(folder / "manifest.json")
    cases = heldout_suite(layout_seed)
    if (plan["cases"] != cases or plan["layout_seed"] != layout_seed or
            plan.get("command_delay_steps", 0) != delay or plan["onnx_backend"] != "openvino"):
        raise ValueError(f"Unexpected protocol in {folder}")
    payload = read(folder / "benchmark_summary.json")
    runs = ordered_runs(payload["episodes"], presets, cases)
    if "comparison_group" in plan and any(row.get("comparison_group")!=plan["comparison_group"]
                                         for run in runs for row in run):
        raise ValueError(f"Episode comparison group differs from manifest in {folder}")
    return [dict(row, layout_seed=layout_seed) for run in runs for row in run]


def clearance(rows):
    vals = np.array([r["min_clearance_m"] for r in rows])
    return dict(n=len(vals), mean_m=float(vals.mean()) if len(vals) else None,
                median_m=float(np.median(vals)) if len(vals) else None,
                p05_m=float(np.quantile(vals, .05)) if len(vals) else None)


def description(rows):
    safe = [r for r in rows if r["safe_completed"]]
    params={r["params"] for r in rows}
    if len(params)!=1:
        raise ValueError(f"Inconsistent deployment parameter counts in one method: {params}")
    return dict(**describe(rows), deployment_parameters=params.pop(), clearance_all=clearance(rows), clearance_safe=clearance(safe))


def buckets(rows, field):
    out = defaultdict(list)
    for r in rows:
        out[r[field]].append(r)
    return out


def detailed(rows):
    return dict(all=description(rows), **{
        field: {k: description(v) for k, v in buckets(rows, field).items()}
        for field in ("family", "pattern", "preset")
    })


def layout_key(r):
    return (r["family"], r["layout_seed"], r["layout_pair"])


def distributions(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[layout_key(r)].append(r)
    keys = sorted(grouped)
    means = np.array([[np.mean([r[k] for r in grouped[key]]) for k in ("safe_completed", "min_clearance_m")]
                      for key in keys])
    return keys, means


def sampled(keys, values):
    groups = Counter(k[0] for k in keys)
    rng = np.random.default_rng(101)
    # Match the frozen protocol's draw order, family by family within each replicate.
    offsets = np.cumsum([0, *groups.values()])
    draws = np.concatenate([np.zeros(k, int) + i for i, k in enumerate(groups.values())])
    widths = np.asarray(list(groups.values()))[draws]
    indices = rng.integers(widths, size=(10000, len(keys))) + offsets[draws]
    return values[indices].mean(1)


def pass_ci(rows):
    keys, means = distributions(rows)
    boot = sampled(keys, 100 * means[:, 0])
    return dict(**description(rows), n_base_layouts=len(keys), ci95_pct=np.quantile(boot, [.025, .975]).tolist())


def common_safe(rows, ref):
    names = {r["preset"] for r in rows}
    deterministic = len(names) == 1 and family_name(next(iter(names))) == next(iter(names))
    def key(r):
        return r["layout_seed"], r["case"], None if deterministic else r["preset"].rsplit("_s", 1)[1]
    index = {key(r): r for r in rows}
    shared = [(index[key(r)], r) for r in ref if r["safe_completed"] and index[key(r)]["safe_completed"]]
    return dict(paired_seed_mirrors=len(shared), method=clearance([a for a,b in shared]),
                reference=clearance([b for a,b in shared]),
                deterministic_reused_across_reference_seeds=deterministic)


def paired(rows, ref):
    keys, values = distributions(rows)
    other, control = distributions(ref)
    if other != keys:
        raise ValueError("Unpaired layouts")
    diff = 100 * (values[:, 0] - control[:, 0])
    boot = sampled(keys, diff)
    obs = float(diff.mean())
    gaps = values[:, 1] - control[:, 1]
    ranked = gaps[abs(gaps) > 1e-12]
    test = wilcoxon(ranked, alternative="two-sided") if len(ranked) else None
    return dict(n_base_layouts=len(keys), diff_pp=obs, ci95_pp=np.quantile(boot,[.025,.975]).tolist(),
                p_empirical=float((1 + np.count_nonzero(abs(boot-obs) >= abs(obs)-1e-12)) / 10001),
                clearance_wilcoxon=dict(nonzero=len(ranked), mean_difference_m=float(gaps.mean()),
                    statistic=float(test.statistic) if test else 0., p=float(test.pvalue) if test else 1.),
                common_pass_clearance=common_safe(rows, ref))
