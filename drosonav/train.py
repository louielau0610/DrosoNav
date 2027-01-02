"""Train DrosoNav with recurrent PPO on the five-family curriculum."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils._pytree import tree_leaves, tree_map

from drosonav import DrosoNav, PUBLISHED_SEEDS
from drosonav.surrogate import REWARD, REWARD_V2, advance, initial_plant, pack_worlds, sense
from drosonav.scenarios import curriculum_batch, validation_suite, VALIDATION_LAYOUT_SEED
from drosonav.platform.experiment import save_json


METHOD = "flynav_core_v2"
DEFAULT_OUTPUT = Path("runs/drosonav")


@dataclass
class TrainingSchedule:
    batch: int = 64
    steps: int = 256
    window: int = 32
    rounds: int = 40
    epochs: int = 4
    minibatch_lanes: int = 32
    validate_every: int = 8
    validation_steps: int = 540
    validation_pairs: int = 4
    learning_rate: float = 0.001
    actor_lr_factor: float = 3.0
    rollout_window: int = 4
    potential_horizon_m: float = 3.0
    timeout_penalty: float = 12.0


def select(a, reset, fallback):
    return torch.where(reset.reshape((-1,) + (1,) * (a.ndim - 1)), fallback, a)


def reset_episode(plant, state, done, initial, initial_state):
    plant = type(plant)(*(select(a, done, b) for a, b in zip(plant, initial)))
    return plant, tuple(select(a, done, b) for a, b in zip(state, initial_state))


def log_prob(action, mean, log_std):
    scale = log_std.clamp(-2.8, -0.25)
    return (-0.5 * ((action - mean) * (-scale).exp()).square() - scale - 0.5 * math.log(2.0 * math.pi)).sum(-1)


class Window:
    """Capture fixed-shape CUDA windows with eager execution for CPU development."""

    def __init__(self, function, optimizer=None, model=None, capture=False):
        self.function, self.optimizer, self.model = function, optimizer, model
        self.capture = capture
        self.graph = None

    def call(self, inputs):
        outputs = self.function(*inputs)
        if self.optimizer is not None:
            outputs[-1].backward()
        return outputs

    def __call__(self, *inputs):
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
        if self.capture:
            if self.graph is None:
                self.static = tree_map(lambda x: x.detach().clone(), inputs)
                warm = torch.cuda.Stream()
                warm.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warm):
                    self.call(self.static)
                torch.cuda.current_stream().wait_stream(warm)
                if self.optimizer is not None:
                    self.optimizer.zero_grad(set_to_none=True)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.outputs = self.call(self.static)
                if self.optimizer is not None:
                    self.grads = [p.grad for p in self.model.parameters()]
            for target, source in zip(tree_leaves(self.static), tree_leaves(inputs)):
                target.copy_(source)
            self.graph.replay()
            outputs = self.outputs
            if self.optimizer is not None:
                for param, grad in zip(self.model.parameters(), self.grads):
                    param.grad = grad
        else:
            outputs = self.call(inputs)
        if self.optimizer is not None:
            self.grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, foreach=True)
            self.optimizer.step()
        return tree_map(lambda x: x.detach(), outputs)


def rollout_window(model, world, plant, state, sensor, exploration, initial_state, mode):
    rollout = []
    first_plant = initial_plant(world)
    for k in range(len(sensor)):
        ego, objects, tracks, age = sense(world, plant, sensor[k])
        mean, value, state, _ = model.policy(
            ego, objects, state, with_value=mode == "collect", body_extent=world.extent,
            intent_noise=exploration[k, :, :1],
        )
        latent = mean if mode == "validate" else mean + model.log_std.clamp(-2.8, -0.25).exp() * exploration[k, :, 1:3]
        plant, reward, done, safe, contact, boundary, gap = advance(world, plant, model.decode(latent), tracks, age)
        if mode == "collect":
            rollout.append((ego, objects, latent, value, log_prob(latent, mean, model.log_std),
                            reward, done, safe, contact))
        else:
            rollout.append((safe, contact, boundary, done, gap))
        plant, state = reset_episode(plant, state, done, first_plant, initial_state)
    return plant, state, tuple(torch.stack(col) for col in zip(*rollout))


def ppo_window(model, initial_state, state, extent, exploration, ego, objects, action, old_logp, done, advantage, target):
    logs, values = [], []
    for k in range(len(ego)):
        mean, value, state, _ = model.policy(ego[k], objects[k], state, body_extent=extent,
                                             intent_noise=exploration[k, :, :1])
        logs.append(log_prob(action[k], mean, model.log_std))
        values.append(value)
        state = tuple(select(a, done[k], b) for a, b in zip(state, initial_state))
    ratio = (torch.stack(logs) - old_logp).clamp(-8, 8).exp()
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
    value = torch.stack(values)
    value_loss = F.smooth_l1_loss(value, target, beta=2.0)
    objective = -surrogate.mean() + 0.5 * value_loss - 0.005 * model.log_std.clamp(-2.8, -0.25).sum()
    diagnostics = torch.stack(((ratio-1.0-ratio.log()).mean(), (ratio.sub(1).abs() > 0.2).float().mean(), value_loss))
    return diagnostics.detach(), objective


def advantages(rewards, values, done, bootstrap):
    gae = torch.zeros_like(values[0])
    result = []
    for i in reversed(range(len(values))):
        live = (~done[i]).float()
        error = rewards[i] + 0.99 * bootstrap * live - values[i]
        gae = error + 0.99 * 0.95 * live * gae
        result.append(gae)
        bootstrap = values[i]
    advantage = torch.stack(result[::-1])
    return (advantage - advantage.mean()) / advantage.std().clamp_min(1e-5), advantage + values


def rollout_noise(steps, batch, device, seed):
    rng = torch.Generator(device=device).manual_seed(seed)
    sensor = torch.randn((steps, batch, 11, 9), device=device, generator=rng)
    base = torch.randn((steps, batch, 3), device=device, generator=rng)
    return sensor, base


def validate(model, runner, world, cases, sensor, explore, width):
    initial = state = model.initial(len(cases), world.start.device)
    plant = initial_plant(world)
    seen = torch.zeros(len(cases), dtype=torch.bool, device=world.start.device)
    aggregate = torch.zeros((3, len(cases)), dtype=torch.bool, device=seen.device)
    clearance = torch.full((len(cases),), torch.inf, device=seen.device)
    duration = torch.zeros_like(clearance)
    for i in range(0, len(sensor), width):
        plant, state, flags = runner(world, plant, state, sensor[i:i + width], explore[i:i + width], initial)
        passed, contact, boundary, done, gap = flags
        # Training windows reset lanes. Only the first episode counts in validation.
        first = (done.cumsum(0) == done) & ~seen
        aggregate = aggregate | (torch.stack((passed, contact, boundary)) & first).any(1)
        clearance = torch.minimum(clearance, torch.where(first, gap, torch.inf).amin(0))
        duration = duration + first.sum(0) * model.p.step_s
        seen = seen | done.any(0)
    flags = aggregate.T.cpu().numpy()
    by_family = {}
    for i, case in enumerate(cases):
        row = by_family.setdefault(case["family"], dict(n=0, passed=0, contacts=0, boundary=0))
        row["n"] += 1
        for k, value in zip(("passed", "contacts", "boundary"), flags[i]):
            row[k] += int(value)
    diagnoses = []
    for c, (safe, hit, edge), gap, time_s in zip(cases, flags, clearance.tolist(), duration.tolist()):
        diagnoses.append(dict(case=c["name"], family=c["family"], pattern=c["pattern"], elapsed_s=time_s,
                              min_axis_gap_m=gap, safe=bool(safe), contact=bool(hit), boundary=bool(edge)))
    passed, contacts, boundary = map(int, flags.sum(0))
    return dict(n=len(cases), passed=passed, contacts=contacts, boundary=boundary,
                timeouts=int((~flags.any(1)).sum()), pass_rate=passed / len(cases), contact_rate=contacts / len(cases), by_family=by_family, episodes=diagnoses)


def configure_windows(model, optimizer, capture):
    def rollout(mode):
        def function(*inputs):
            return rollout_window(model, *inputs, mode=mode)
        return function

    def optimize(*inputs):
        return ppo_window(model, *inputs)

    return (
        Window(torch.no_grad()(rollout("collect")), capture=capture),
        Window(optimize, optimizer, model, capture),
        Window(torch.no_grad()(rollout("validate")), capture=capture),
    )


def train_round(model, world, sensor, explore, config, runners, rng):
    collect, optimize, _ = runners
    plant = initial_plant(world)
    initial = state = model.initial(len(world.start), world.start.device)
    data, starts = [], []
    width = config.window
    for i in range(0, len(sensor), config.rollout_window):
        if i % width == 0:
            starts.append(tuple(t.detach().clone() for t in state))
        sl = slice(i, i + config.rollout_window)
        plant, state, arrays = collect(world, plant, state, sensor[sl], explore[sl], initial)
        data.append(tuple(t.detach().clone() for t in arrays))
    ego, objects, action, value, old_logp, reward, done, safe, contact = map(torch.cat, zip(*data))
    with torch.no_grad():
        boot_ego, boot_objects, _, _ = sense(world, plant, sensor[-1])
        _, bootstrap, _, _ = model.policy(boot_ego, boot_objects, state, body_extent=world.extent)
        advantage, target = advantages(reward, value, done, bootstrap)
    # The exogenous standard normal innovation is recorded per time and lane.
    # Its parameter-independent density cancels in the joint importance ratio.
    losses = []
    for _ in range(config.epochs):
        groups = rng.permutation(len(world.start)).reshape(-1, config.minibatch_lanes)
        for index in rng.permutation(len(starts) * len(groups)):
            k, group = divmod(index, len(groups))
            lanes = torch.as_tensor(groups[group], device=world.start.device)
            sl = slice(k * width, (k + 1) * width)
            replay = [a[sl][:, lanes] for a in (explore, ego, objects, action, old_logp, done, advantage, target)]
            diagnostics, loss = optimize(tuple(x[lanes] for x in initial), tuple(x[lanes] for x in starts[k]),
                             world.extent[lanes], *replay)
            losses.append(torch.cat((loss.reshape(1), diagnostics, optimize.grad_norm.reshape(1))).clone())
    values = torch.stack(losses).mean(0).tolist()
    diagnostics = dict(zip(("loss", "approx_kl", "clip_fraction", "value_loss", "preclip_grad_norm"), values))
    return dict(diagnostics, rollout_completions=int(safe.sum()), rollout_contacts=int(contact.sum()),
                rollout_terminals=int(done.sum()))


def optimizer_steps(config):
    return config.epochs * (config.steps // config.window) * (config.batch // config.minibatch_lanes)


def anneal(optimizer, config, fraction):
    from drosonav.cuda_graph_engine import set_optimizer_lr_safe

    rate = config.learning_rate * (0.12 + 0.88 * (1.0 + math.cos(math.pi * fraction)) / 2)
    for group in optimizer.param_groups:
        set_optimizer_lr_safe(group, rate * group["lr_factor"] * group.get("kl_scale", 1.0))


def adjust_actor_rate(optimizer, kl):
    # Same bounded feedback law for every architecture. Adam saves kl_scale
    # with its parameter groups, including when a run resumes.
    actor = optimizer.param_groups[0]
    factor = 1.25 if kl < 0.005 else 0.8 if kl > 0.04 else 1.0
    actor["kl_scale"] = min(4.0, max(0.12, factor * actor.get("kl_scale", 1.0)))


def create_optimizer(model, config, device):
    actor = [p for n, p in model.named_parameters() if not n.startswith("critic.")]
    groups = [dict(params=actor, lr_factor=config.actor_lr_factor),
              dict(params=model.critic.parameters(), lr_factor=1.0)]
    return torch.optim.Adam(groups, lr=config.learning_rate, fused=device.type == "cuda")


def checkpoint(folder, model, optimizer, method, seed, config, rows, round_index, provenance):
    path = folder / f"round_{round_index:03d}.pt"
    payload = dict(
        architecture=model.architecture, parameters=asdict(model.p), model=model.state_dict(),
        optimizer=optimizer.state_dict(), round_index=round_index, curves=rows,
        training=dict(method=method, seed=seed, schedule=asdict(config), reward=REWARD,
                      initialization="fresh PyTorch initialization with architectural priors",
                      validation_layout_seed=VALIDATION_LAYOUT_SEED) | provenance,
    )
    staged = path.with_suffix(".pending")
    torch.save(payload, staged)
    staged.replace(path)
    return path


def train_one(output, method, seed, config, device, graphs, resume, *, fast_graphs=False, triton_rollout=False):
    from drosonav.cuda_graph_engine import (
        HardenedPPOGraphTrainer,
        create_capturable_optimizer,
        get_optimizer_lr_float,
    )

    torch.manual_seed(seed)
    model = DrosoNav().to(device)
    optimizer = create_capturable_optimizer(model, config, device) if fast_graphs else create_optimizer(model, config, device)
    folder = output / "train" / method / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    profile, delay_max = "v2", 1
    reward_options = dict(
        route_axis=True, action_delay_max=delay_max, time_cost=REWARD_V2["time"],
        clearance_gain=REWARD_V2["clearance"], clearance_margin=REWARD_V2["clearance_margin"],
        failure_penalty=REWARD_V2["failure"], velocity_lag_max=REWARD_V2["velocity_lag_max"],
    )
    provenance = dict(profile=profile, action_delay_max=delay_max, reward=REWARD_V2,
                      curriculum="aligned multi-crosser, balanced stage 4, randomized velocity lag")
    if not resume and any(folder.glob("round_*.pt")):
        raise FileExistsError(f"Checkpoints already exist in {folder}. Use --resume or a new output.")
    rounds = sorted(folder.glob("round_*.pt")) if resume else []
    if rounds:
        payload = torch.load(rounds[-1], map_location=device, weights_only=True)
        prior = payload["training"]
        if (prior["schedule"] != asdict(config) or prior["reward"] != provenance.get("reward", REWARD)
                or prior["method"] != method or prior["seed"] != seed
                or prior.get("profile", "v1") != profile
                or prior.get("action_delay_max", 0) != delay_max):
            raise ValueError("The resumed schedule or reward differs from the saved run")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        begin, rows = payload["round_index"], payload["curves"]
    else:
        begin, rows = 0, []
    cases, rng = validation_suite(config.validation_pairs)
    save_json(output / "validation_manifest.json", dict(seed=VALIDATION_LAYOUT_SEED, cases=cases, profile=profile,
                                                       steps=config.validation_steps, first_episode_only=True))
    val = pack_worlds(cases, rng, config.validation_steps, device, randomized=False,
                      potential_horizon_m=config.potential_horizon_m, timeout_penalty=config.timeout_penalty, **reward_options)
    sensor, exploration = rollout_noise(config.validation_steps, len(cases), device, VALIDATION_LAYOUT_SEED + 7)
    runners = configure_windows(model, optimizer, graphs)
    _, _, validation = runners
    fast_trainer = (
        HardenedPPOGraphTrainer(
            model, optimizer, config, device, capture=graphs, triton_rollout=triton_rollout
        )
        if fast_graphs
        else None
    )

    def report(index, stage, loss):
        result = validate(model, validation, val, cases, sensor, exploration, config.rollout_window)
        row = dict(method=method, seed=seed, stage=stage, round=index, loss=loss["loss"] if loss else None, ppo=loss,
                   environment_steps=index * config.batch * config.steps,
                   optimizer_steps=index * optimizer_steps(config), **result)
        rows.append(row)
        checkpoint(folder, model, optimizer, method, seed, config, rows, index, provenance)
        save_json(folder / "learning_curve.json", rows)
        print(f"{method} seed={seed} stage={stage} round={index} steps={row['environment_steps']} "
              f"val_pass={row['passed']}/{row['n']} val_contact={row['contacts']}/{row['n']}", flush=True)

    if not rows:
        report(0, 0, None)
    for index in range(begin + 1, 5 * config.rounds + 1):
        start = time.perf_counter()
        stage, offset = divmod(index - 1, config.rounds)
        fraction = (index - 1) / max(1, 5 * config.rounds - 1)
        layout_index = index
        specs, rng = curriculum_batch(seed, stage, index, config.batch)
        world = pack_worlds(specs, rng, config.steps, device, randomized=True,
                            potential_horizon_m=config.potential_horizon_m, timeout_penalty=config.timeout_penalty, **reward_options)
        noise, explore = rollout_noise(config.steps, config.batch, device, 700_000 + seed * 100 + layout_index)
        anneal(optimizer, config, fraction)
        explore[..., 0] *= 1.35 - 0.35 * fraction
        if fast_trainer is not None:
            loss = fast_trainer.run_round(world, noise, explore, rng)
        else:
            loss = train_round(model, world, noise, explore, config, runners, rng)
        loss["actor_lr"] = get_optimizer_lr_float(optimizer.param_groups[0])
        adjust_actor_rate(optimizer, loss["approx_kl"])
        if not math.isfinite(loss["loss"]):
            raise FloatingPointError(f"Nonfinite training loss in {method}, seed {seed}, round {index}")
        with (folder / "ppo.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(round=index, stage=stage, **loss)) + "\n")
        print(f"{method} seed={seed} round={index} mode=PPO "
              f"loss={loss['loss']:.5f} kl={loss['approx_kl']:.4f} wall_s={time.perf_counter() - start:.2f}", flush=True)
        if index % config.validate_every == 0 or offset + 1 == config.rounds:
            report(index, stage, loss)
    # Use the equal, completed curriculum budget for every reported checkpoint.
    final = torch.load(folder / f"round_{5 * config.rounds:03d}.pt", map_location="cpu", weights_only=True)
    final.pop("optimizer")
    final.pop("curves")
    final["training"].update(environment_steps=rows[-1]["environment_steps"], optimizer_steps=rows[-1]["optimizer_steps"])
    torch.save(final, folder / "selected.pt")
    return rows


def save_curves(output, config):
    data = []
    for path in sorted((output / "train").glob("*/seed_*/learning_curve.json")):
        data.extend(json.loads(path.read_text(encoding="utf-8")))
    save_json(output / "learning_curves.json", dict(schedule=asdict(config), validation_layout_seed=VALIDATION_LAYOUT_SEED, rows=data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=PUBLISHED_SEEDS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eager", action="store_true", help="Use uncaptured PyTorch windows")
    parser.add_argument("--fast-graphs", action="store_true", help="Use hardened hoisted-World + in-graph Adam CUDA Graphs")
    parser.add_argument("--triton-rollout", action="store_true", help="Enable Triton kernel fusion inside rollout CUDA Graph (requires --fast-graphs on Linux CUDA)")
    for key, value in asdict(TrainingSchedule()).items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args()
    schedule = TrainingSchedule(**{key: getattr(args, key) for key in asdict(TrainingSchedule())})
    if (schedule.steps % schedule.window or schedule.window % schedule.rollout_window
            or schedule.validation_steps % schedule.rollout_window or schedule.batch % schedule.minibatch_lanes):
        parser.error("Rollout lengths, recurrent chunks and lane minibatches must divide evenly")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    method = METHOD
    for seed in args.seeds:
        train_one(
            args.output,
            method,
            seed,
            schedule,
            device,
            device.type == "cuda" and not args.eager,
            args.resume,
            fast_graphs=args.fast_graphs,
            triton_rollout=args.triton_rollout,
        )
        target = args.output / "trained_models" / f"{method}_s{seed}.pt"
        target.parent.mkdir(exist_ok=True)
        staged = target.with_suffix(".pending")
        shutil.copyfile(args.output / "train" / method / f"seed_{seed}" / "selected.pt", staged)
        staged.replace(target)
        save_curves(args.output, schedule)
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
