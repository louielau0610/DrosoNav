"""Identical sensing, curriculum and optimizer budgets for FlyNavCore and GRU."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils._pytree import tree_leaves, tree_map

from channel_competition.bio_navigation import BioParameters
from channel_competition.flynav_core import FlyNavCore, FlyNavCoreConfig, load_core
from channel_competition.gru_navigation import BodyAwareGRUNetwork, GRU_UNITS
from channel_competition.paper_proxy import REWARD, advance, initial_plant, pack_worlds, sense
from channel_competition.paper_worlds import curriculum_batch, egress_batch, validation_suite, VALIDATION_LAYOUT_SEED
from common.experiment import save_json


CAPACITY = {"flynav_core": 8, "flynav_core_u4": 4, "flynav_core_u16": 16}
METHODS = (*CAPACITY, *GRU_UNITS)
SEEDS = (101, 202, 303)
DEFAULT_OUTPUT = Path("runs/paper_v1")


@dataclass
class TrainingSchedule:
    batch: int = 48
    steps: int = 192
    window: int = 12
    rounds: int = 12
    ppo_rounds: int = 2
    validate_every: int = 3
    validation_steps: int = 288
    validation_pairs: int = 4
    learning_rate: float = 0.0025


def new_model(method):
    if method in CAPACITY:
        return FlyNavCore(FlyNavCoreConfig(units=CAPACITY[method]))
    return BodyAwareGRUNetwork(BioParameters(units=GRU_UNITS[method]))


def select(a, reset, fallback):
    return torch.where(reset.reshape((-1,) + (1,) * (a.ndim - 1)), fallback, a)


def reset_episode(plant, state, done, initial, initial_state):
    plant = type(plant)(*(select(a, done, b) for a, b in zip(plant, initial)))
    return plant, tuple(select(a, done, b) for a, b in zip(state, initial_state))


def log_prob(action, mean, log_std):
    scale = log_std.clamp(-4.0, 0.0)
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
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, foreach=True)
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
        latent = mean if mode == "validate" else mean + model.log_std.clamp(-4.0, 0.0).exp() * exploration[k, :, 1:]
        plant, reward, done, safe, contact, boundary, gap = advance(world, plant, model.decode(latent), tracks, age)
        if mode == "collect":
            rollout.append((ego, objects, latent, value, log_prob(latent, mean, model.log_std), reward, done))
        elif mode == "bptt":
            rollout.append(reward)
        else:
            rollout.append((safe, contact, boundary, done, gap))
        plant, state = reset_episode(plant, state, done, first_plant, initial_state)
    if mode == "bptt":
        return plant, state, -torch.stack(rollout).mean()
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
    value_loss = F.smooth_l1_loss(torch.stack(values), target)
    return (-surrogate.mean() + 0.5 * value_loss - 0.004 * model.log_std.mean(),)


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
    return (torch.randn((steps, batch, 11, 9), device=device, generator=rng),
            torch.randn((steps, batch, 3), device=device, generator=rng))


def validate(model, runner, world, cases, sensor, explore, width):
    initial = state = model.initial(len(cases), world.start.device)
    plant = initial_plant(world)
    seen = torch.zeros(len(cases), dtype=torch.bool, device=world.start.device)
    aggregate = torch.zeros((3, len(cases)), dtype=torch.bool, device=seen.device)
    for i in range(0, len(sensor), width):
        plant, state, flags = runner(world, plant, state, sensor[i:i + width], explore[i:i + width], initial)
        passed, contact, boundary, done, _ = flags
        # Training windows reset lanes. Only the first episode counts in validation.
        first = (done.cumsum(0) == done) & ~seen
        aggregate = aggregate | (torch.stack((passed, contact, boundary)) & first).any(1)
        seen = seen | done.any(0)
    flags = aggregate.T.cpu().numpy()
    by_family = {}
    for i, case in enumerate(cases):
        row = by_family.setdefault(case["family"], dict(n=0, passed=0, contacts=0, boundary=0))
        row["n"] += 1
        for k, value in zip(("passed", "contacts", "boundary"), flags[i]):
            row[k] += int(value)
    passed, contacts, boundary = map(int, flags.sum(0))
    return dict(n=len(cases), passed=passed, contacts=contacts, boundary=boundary,
                pass_rate=passed / len(cases), contact_rate=contacts / len(cases), by_family=by_family)


def configure_windows(model, optimizer, capture):
    def rollout(mode):
        def function(*inputs):
            return rollout_window(model, *inputs, mode=mode)
        return function

    def optimize(*inputs):
        return ppo_window(model, *inputs)

    return (
        Window(rollout("bptt"), optimizer, model, capture),
        Window(torch.no_grad()(rollout("collect")), capture=capture),
        Window(optimize, optimizer, model, capture),
        Window(torch.no_grad()(rollout("validate")), capture=capture),
    )


def train_round(model, world, sensor, explore, width, runners, use_ppo):
    pathwise, collect, optimize, _ = runners
    plant = initial_plant(world)
    initial = state = model.initial(len(world.start), world.start.device)
    if not use_ppo:
        for i in range(0, len(sensor), width):
            plant, state, loss = pathwise(world, plant, state, sensor[i:i + width], explore[i:i + width], initial)
        return float(loss)
    data, starts = [], []
    for i in range(0, len(sensor), width):
        starts.append(tuple(t.detach().clone() for t in state))
        plant, state, arrays = collect(world, plant, state, sensor[i:i + width], explore[i:i + width], initial)
        data.append(tuple(t.detach().clone() for t in arrays))
    ego, objects, action, value, old_logp, reward, done = map(torch.cat, zip(*data))
    with torch.no_grad():
        boot_ego, boot_objects, _, _ = sense(world, plant, sensor[-1])
        _, bootstrap, _, _ = model.policy(boot_ego, boot_objects, state, body_extent=world.extent)
        advantage, target = advantages(reward, value, done, bootstrap)
    for k, start in enumerate(starts):
        s = slice(k * width, (k + 1) * width)
        loss, = optimize(initial, start, world.extent, explore[s], ego[s], objects[s], action[s], old_logp[s],
                         done[s], advantage[s], target[s])
    return float(loss)


def checkpoint(folder, model, optimizer, method, seed, config, rows, round_index):
    path = folder / f"round_{round_index:03d}.pt"
    payload = dict(
        architecture=model.architecture, parameters=asdict(model.p), model=model.state_dict(),
        optimizer=optimizer.state_dict(), round_index=round_index, curves=rows,
        training=dict(method=method, seed=seed, schedule=asdict(config), reward=REWARD,
                      initialization="fresh PyTorch initialization with architectural priors",
                      validation_layout_seed=VALIDATION_LAYOUT_SEED),
    )
    if method in CAPACITY:
        payload["config"] = asdict(model.config)
    staged = path.with_suffix(".pending")
    torch.save(payload, staged)
    staged.replace(path)
    return path


def train_one(output, method, seed, config, device, graphs, resume):
    torch.manual_seed(seed)
    model = new_model(method).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, fused=device.type == "cuda")
    folder = output / "train" / method / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    rounds = sorted(folder.glob("round_*.pt")) if resume else []
    if rounds:
        payload = torch.load(rounds[-1], map_location=device, weights_only=True)
        if payload["training"]["schedule"] != asdict(config):
            raise ValueError("The resumed training schedule differs from the saved run")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        begin, rows = payload["round_index"], payload["curves"]
    else:
        begin, rows = 0, []
    cases, rng = validation_suite(config.validation_pairs)
    val = pack_worlds(cases, rng, config.validation_steps, device, randomized=False)
    sensor, exploration = rollout_noise(config.validation_steps, len(cases), device, VALIDATION_LAYOUT_SEED + 7)
    runners = configure_windows(model, optimizer, graphs)
    _, _, _, validation = runners

    def report(index, stage, loss):
        result = validate(model, validation, val, cases, sensor, exploration, config.window)
        row = dict(method=method, seed=seed, stage=stage, round=index, loss=loss,
                   environment_steps=index * config.batch * config.steps,
                   optimizer_steps=index * (config.steps // config.window), **result)
        rows.append(row)
        checkpoint(folder, model, optimizer, method, seed, config, rows, index)
        save_json(folder / "learning_curve.json", rows)
        print(f"{method} seed={seed} stage={stage} round={index} steps={row['environment_steps']} "
              f"val_pass={row['passed']}/{row['n']} val_contact={row['contacts']}/{row['n']}", flush=True)

    if not rows:
        report(0, 0, None)
    for index in range(begin + 1, 4 * config.rounds + 1):
        start = time.perf_counter()
        stage, offset = divmod(index - 1, config.rounds)
        specs, rng = curriculum_batch(seed, stage + 1, index, config.batch)
        world = pack_worlds(specs, rng, config.steps, device, randomized=True)
        noise, explore = rollout_noise(config.steps, config.batch, device, 700_000 + seed * 100 + index)
        is_ppo = offset >= config.rounds - config.ppo_rounds
        loss = train_round(model, world, noise, explore, config.window, runners, is_ppo)
        if not math.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training loss in {method}, seed {seed}, round {index}")
        print(f"{method} seed={seed} round={index} mode={'PPO' if is_ppo else 'BPTT'} "
              f"loss={loss:.5f} wall_s={time.perf_counter() - start:.2f}", flush=True)
        if index % config.validate_every == 0 or offset + 1 == config.rounds:
            report(index, stage + 1, loss)
    # Use the equal, completed curriculum budget for every reported checkpoint.
    final = torch.load(folder / f"round_{4 * config.rounds:03d}.pt", map_location="cpu", weights_only=True)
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


def train_egress(output, initial_checkpoint, config, device, graphs):
    """Offline transfer on synthetic fields using direct reward and delayed wheel response."""
    model, parent = load_core(initial_checkpoint)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, fused=device.type == "cuda")
    runners = configure_windows(model, optimizer, graphs)
    cases, rng = egress_batch(983, 0, config.validation_pairs * 10)
    validation = pack_worlds(cases, rng, config.validation_steps, device, randomized=False)
    sensor, noise = rollout_noise(config.validation_steps, len(cases), device, 3_960_013)
    seed = parent["seed"]
    records = []
    output.mkdir(parents=True, exist_ok=True)
    for i in range(config.rounds + 1):
        if i:
            specs, rng = egress_batch(seed, i, config.batch)
            world = pack_worlds(specs, rng, config.steps, device, randomized=True)
            observed, sample = rollout_noise(config.steps, config.batch, device, 3_970_000 + i + seed)
            loss = train_round(model, world, observed, sample, config.window, runners, i > config.rounds - config.ppo_rounds)
            if not math.isfinite(loss):
                raise FloatingPointError(f"Nonfinite Go2-W adaptation loss at round {i}")
        if i % config.validate_every == 0 or i == config.rounds:
            result = validate(model, runners[-1], validation, cases, sensor, noise, config.window)
            records.append(dict(round=i, environment_steps=i * config.steps * config.batch, **result))
            print(f"field adaptation round={i} safe={result['passed']}/{result['n']} "
                  f"contacts={result['contacts']}/{result['n']}", flush=True)
            save_json(output / "field_learning_curve.json", records)
    additional = dict(
        parent=str(initial_checkpoint.resolve()), schedule=asdict(config),
        environment_steps=config.rounds * config.steps * config.batch,
        optimizer_steps=config.rounds * config.steps // config.window,
        supervision="Differentiable geometry and reward from independently generated static worlds",
    )
    torch.save(
        dict(architecture=model.architecture, parameters=asdict(model.p), config=asdict(model.config),
             model=model.cpu().state_dict(), training=parent | {"egress_adaptation": additional}),
        output / "selected.pt",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--models", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--egress-checkpoint", type=Path, help="Adapt a trained core to synthetic Go2-W short exits")
    parser.add_argument("--eager", action="store_true", help="Use uncaptured PyTorch windows")
    for key, value in asdict(TrainingSchedule()).items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args()
    schedule = TrainingSchedule(**{key: getattr(args, key) for key in asdict(TrainingSchedule())})
    if schedule.steps % schedule.window or schedule.validation_steps % schedule.window:
        parser.error("--steps and --validation-steps must be multiples of --window")
    if not 0 < schedule.ppo_rounds < schedule.rounds:
        parser.error("Each stage needs both BPTT and PPO rounds")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    if args.egress_checkpoint is not None:
        train_egress(args.output, args.egress_checkpoint, schedule, device, device.type == "cuda" and not args.eager)
        return
    for method in args.models:
        seeds = args.seeds[:1] if method in ("flynav_core_u4", "flynav_core_u16") else args.seeds
        for seed in seeds:
            train_one(args.output, method, seed, schedule, device, device.type == "cuda" and not args.eager, args.resume)
            save_curves(args.output, schedule)
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
