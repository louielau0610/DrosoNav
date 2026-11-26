"""Replay M5 from each controller's own causal inputs, without rerunning physics."""

import csv
from pathlib import Path

import torch
from torch.nn import functional as F

from channel_competition.eval_go2w_pure_neural import PACKAGE
from channel_competition.flynav_core import load_core
from channel_competition.paper_benchmark import P0_ABLATIONS
from channel_competition.rss_p0_summary import FORMAL, FULL, ROOT, read
from common.experiment import save_json


@torch.inference_mode()
def replay(model, episode, dest):
    ticks = read(Path(episode["neural_trace"]))
    ego = torch.tensor([t["observation"] for t in ticks])
    boxes = torch.tensor([t["objects"] for t in ticks])
    senses = model.sensory(ego, boxes)
    keys, mem = model.initial(1)[-2:]
    path = dest / (episode["case"] + ".csv")
    peaks, errors, active = {}, {}, 0
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = None
        for i, tick in enumerate(ticks):
            dt = model.p.step_s if i == 0 else tick["time_s"] - ticks[i-1]["time_s"]
            geom = [v[i:i+1] for v in senses["geometry"]]
            sample = dict(senses, moving=senses["moving"][i:i+1], approach=senses["approach"][i:i+1])
            native = torch.tensor([tick["native_forward"]])
            drive, _, (keys, mem), trace = model.track_yield(
                ego[i:i+1], boxes[i:i+1], sample, geom, keys, mem, native, dt, diagnostics=True)
            for k in ("yield_memory", "yield_trigger", "upstream_withdrawal_by_track"):
                recorded = torch.tensor(tick[k])
                error = float((recorded - trace[k].flatten()).abs().max())
                errors[k] = max(errors.get(k, 0.0), error)
            # The simulator's per-slot object names are used only for attribution.
            names = tick["evaluation_object_names"]
            columns = [j for j,n in enumerate(names) if n == episode["pattern"]]
            for j in columns or [None]:
                record = dict(time_s=tick["time_s"], seen=j is not None, slot=j,
                              track_key=None if j is None else tick["object_identities"][j],
                              native_forward=float(native.item()), drive=float(drive.item()),
                              command_mps=tick["command"][0])
                for name, value in trace.items():
                    flat = value.flatten()
                    record[name] = (float(flat[0]) if flat.numel() == 1 else
                                    float(flat[j]) if j is not None else None)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=record.keys())
                    writer.writeheader()
                writer.writerow(record)
                if j is not None:
                    active += 1
                    for name in ("yield_trigger", "yield_memory", "upstream_withdrawal_by_track", "brake"):
                        if name not in peaks or record[name] > peaks[name][name]:
                            peaks[name] = record.copy()
    return dict(case=episode["case"], pattern=episode["pattern"], safe_completed=episode["safe_completed"],
                ticks=len(ticks), target_track_samples=active, peaks=peaks, max_replay_errors=errors, csv=path.as_posix())


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    old = read(FORMAL / "heldout100/benchmark_summary.json")["episodes"]
    new = read(ROOT / "heldout100_ablations/benchmark_summary.json")["episodes"]
    summary = {}
    for method, options, pool in ((FULL, {}, old), ("core_global_clamp", {"global_clamp_ablation": True}, old),
                                  *((m, P0_ABLATIONS[m], new) for m in ("core_mask_only_yield","core_undirected_yield"))):
        model, _ = load_core(PACKAGE / "models/flynav_core/flynav_core_s101.pt", options)
        dest = ROOT / "track_activity" / method
        dest.mkdir(parents=True, exist_ok=True)
        probes = [r for r in pool if r["preset"] == method and r["pattern"] in ("arc", "rear")]
        if len(probes) != 14:
            raise ValueError(f"Missing paired traces for {method}")
        rows = [replay(model, r, dest) for r in probes]
        summary[method] = dict(episodes=rows, withdrawal_gain=float(model.track_yield.raw_upstream_withdrawal.sigmoid()),
                               brake_gain=float(F.softplus(model.track_yield.raw_yield_brake)),
                               memory_tau_s=float(F.softplus(model.track_yield.raw_yield_tau)))
    save_json(ROOT / "track_activity_summary.json", dict(methods=summary,
              scope="Original full and global clamp traces plus both intervention rollouts. Replay M5 on each recorded sequence from tick zero. Stage values refer to the labelled actor; blank cells mean unobserved. The upstream_withdrawal field is the maximum across all slots. Per-track errors compare replay with the recorded OpenVINO outputs."))


if __name__ == "__main__":
    main()
