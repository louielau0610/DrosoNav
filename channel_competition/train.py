"""Reproduce the two learned v37 readouts from the saved decision-state batch."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from channel_competition.bio_navigation import BioParameters, DEFAULT_CHECKPOINT
from channel_competition.passage_recovery import FlyPassageRecoveryNetwork
from common.experiment import save_json


PACK = Path(__file__).with_name("data") / "readout_training.npz"
GROUPS = ("before_collision", "safe_handoff", "protected_cross", "protected_cross_a", "protected_phase")


def init_readouts():
    """Keep the inherited trunk, reset the four fitted tensors and their three switches."""
    saved = torch.load(DEFAULT_CHECKPOINT, map_location="cpu", weights_only=True)
    net = FlyPassageRecoveryNetwork(BioParameters(**saved["parameters"]))
    initial = net.state_dict()
    weights = saved["model"]
    for name in (
        "early_midpoint",
        "early_log_gain",
        "forward_context",
        "forward_bias",
        "early_mix",
        "cross_mix",
        "carry_early",
    ):
        weights[name] = initial[name]
    net.load_state_dict(weights)
    return net.requires_grad_(False)


def fit(folder):
    folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    net = init_readouts()
    with np.load(PACK) as saved:
        early = torch.from_numpy(saved["early_values"])
        names = saved["early_names"].tolist()
        group = {
            name: {
                k.split("/")[1]: torch.from_numpy(saved[k])
                for k in saved.files
                if k.startswith(name + "/")
            }
            for name in GROUPS
        }
    params = (net.early_log_gain, net.early_midpoint)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.045)
    for _ in range(90):
        logits = net.early_log_gain.exp() * (early[:, 0] - net.early_midpoint)
        e = F.binary_cross_entropy_with_logits(logits, early[:, 1], reduction="none")
        loss = 0.5 * (e[0] + e[1:].mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
    metrics = dict(
        frozen_trunk=DEFAULT_CHECKPOINT.name,
        data=PACK.name,
        early_updates=90,
        early_midpoint=net.early_midpoint.item(),
        early_gain=net.early_log_gain.exp().item(),
        early_examples=dict(zip(names, early.tolist(), strict=True)),
    )
    net.requires_grad_(False)
    net.forward_context.requires_grad_(True)
    net.forward_bias.requires_grad_(True)
    net.cross_mix.fill_(1.0)
    opt = torch.optim.Adam([net.forward_context, net.forward_bias], lr=0.05)
    tensors = {
        k: torch.cat([g[k] for g in group.values()]) for k in group[GROUPS[0]] if k != "replay_error"
    }
    sizes = [len(g["held"]) for g in group.values()]
    count_states = len(net.initial(1))
    states = tuple(tensors["state_" + str(j)] for j in range(count_states))

    def losses():
        mean, _, _, diag = net.dynamics(
            tensors["features"],
            states,
            with_value=False,
            intent=tensors["held"],
            refresh=tensors["refresh"],
        )
        command = net.motor_command(mean, diag)
        forward = (command[:, 0] - tensors["target"][:, 0]).square()
        return torch.stack([sub.mean() for sub in forward.split(sizes)])

    then = perf_counter()
    for i in range(90):
        error = losses()
        objective = error[:2].mean() + error[2:].mean()
        if i == 0:
            first = error.tolist()
        opt.zero_grad()
        objective.backward()
        opt.step()
    metrics.update(
        forward_updates=90,
        forward_fit_s=perf_counter() - then,
        sizes=dict(zip(GROUPS, sizes, strict=True)),
        initial_mse=first,
        final_mse=losses().tolist(),
        forward_bias=net.forward_bias.item(),
        forward_weights=net.forward_context.tolist(),
        replay_error={k: v["replay_error"].item() for k, v in group.items()},
    )
    save_json(folder / "fit.json", metrics)
    net.early_mix.fill_(1.0)
    net.cross_mix.fill_(1.0)
    net.carry_early.zero_()
    torch.save(
        dict(
            architecture=net.architecture,
            parameters=asdict(net.p),
            model=net.state_dict(),
            training=metrics,
        ),
        folder / "v37.pt",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New experiment directory")
    fit(parser.parse_args().output)
