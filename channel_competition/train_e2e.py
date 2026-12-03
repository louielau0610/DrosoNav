"""Identical sensing, curriculum and optimizer budgets for FlyNavCore and GRU."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils._pytree import tree_leaves, tree_map

from channel_competition.bio_navigation import BioParameters
from channel_competition.flynav_core import FlyNavCore, FlyNavCoreConfig, load_core
from channel_competition.gru_navigation import BodyAwareGRUNetwork, GRU_UNITS, M2_CFC, M2_GRU, M2_GRU_V2, TRACK_ATTN, load_gru
from channel_competition.paper_proxy import REWARD, REWARD_V2, advance, initial_plant, pack_worlds, sense
from channel_competition.paper_worlds import approach_curriculum, curriculum_batch, egress_batch, validation_suite, VALIDATION_LAYOUT_SEED
from common.experiment import save_json


CAPACITY = {"flynav_core": 8, "flynav_core_u4": 4, "flynav_core_u16": 16}
RETRAIN = {
    "flynav_core_retrain_undirected_yield": dict(mask_only_yield_ablation=True, undirected_yield_trigger=True),
    "flynav_core_retrain_single_timescale": dict(single_timescale_ablation=True),
}
V2_METHODS = {
    "flynav_core_v2": dict(dynamic_v2=True),
    "flynav_core_v2_retrain_undirected_yield": dict(
        dynamic_v2=True, mask_only_yield_ablation=True, undirected_yield_trigger=True
    ),
    "flynav_core_v2_retrain_no_retreat_turn": dict(
        dynamic_v2=True, no_yield_retreat_ablation=True, no_yield_steering_ablation=True
    ),
    "flynav_core_v2_retrain_single_timescale": dict(
        dynamic_v2=True, single_timescale_ablation=True
    ),
}
DEFAULT_METHODS = (*CAPACITY, "gru_matched", "gru_large")
BC_BASES = ("gru_m2_matched", "gru_m2_maxpool_large")
BC_PPO = {f"{m}_bc_ppo": m for m in BC_BASES}
BC_PPO_FT = {f"{m}_bc_ppo_ft": m for m in BC_BASES}
BC_START = BC_PPO | BC_PPO_FT
FT_WARMUP = 5
RANDINIT = "flynav_core_v2_randinit"
METHODS = (*CAPACITY, *GRU_UNITS, *RETRAIN, *V2_METHODS, RANDINIT, *BC_START)
SEEDS = (101, 202, 303)
DEFAULT_OUTPUT = Path("runs/flynav_core")


@dataclass
class TrainingSchedule:
    batch: int = 64
    steps: int = 256
    window: int = 32
    rounds: int = 26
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


def method_schedule(method, schedule):
    if method in BC_PPO_FT:
        return replace(schedule, learning_rate=1e-3, actor_lr_factor=0.3)
    return schedule


def new_model(method):
    method = BC_START.get(method, method)
    if method == RANDINIT:
        model = FlyNavCore(FlyNavCoreConfig(dynamic_v2=True))
        with torch.no_grad():
            for name, value in model.named_parameters():
                if name.startswith("critic.") or name == "log_std":
                    continue
                if name.endswith(".weight"):
                    torch.nn.init.xavier_uniform_(value)
                else:
                    value.normal_(0., .35)
        return model
    if method in V2_METHODS:
        return FlyNavCore(FlyNavCoreConfig(**V2_METHODS[method]))
    if method in RETRAIN:
        return FlyNavCore(FlyNavCoreConfig(**RETRAIN[method]))
    if method in CAPACITY:
        return FlyNavCore(FlyNavCoreConfig(units=CAPACITY[method]))
    architecture = (
        TRACK_ATTN if method == "track_attn_gru_m2" else M2_CFC if method == "cfc_m2_matched"
        else M2_GRU_V2 if method == "gru_m2_maxpool_large"
        else M2_GRU if method.startswith("gru_m2_")
        else None
    )
    return BodyAwareGRUNetwork(BioParameters(units=GRU_UNITS[method]), architecture=architecture)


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


def rollout_window(model, world, plant, state, sensor, exploration, initial_state, mode, swept_wheel=False, partial_wheel=False):
    rollout = []
    first_plant = initial_plant(world)
    for k in range(len(sensor)):
        ego, objects, tracks, age = sense(world, plant, sensor[k], partial_wheel=partial_wheel)
        mean, value, state, _ = model.policy(
            ego, objects, state, with_value=mode == "collect", body_extent=world.extent,
            intent_noise=exploration[k, :, :1],
        )
        latent = mean if mode == "validate" else mean + model.log_std.clamp(-2.8, -0.25).exp() * exploration[k, :, 1:3]
        plant, reward, done, safe, contact, boundary, gap = advance(world, plant, model.decode(latent), tracks, age,
                                                                    swept_wheel=swept_wheel)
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


def configure_windows(model, optimizer, capture, *, swept_wheel=False, partial_wheel=False):
    def rollout(mode):
        def function(*inputs):
            return rollout_window(model, *inputs, mode=mode, swept_wheel=swept_wheel, partial_wheel=partial_wheel)
        return function

    def optimize(*inputs):
        return ppo_window(model, *inputs)

    return (
        Window(torch.no_grad()(rollout("collect")), capture=capture),
        Window(optimize, optimizer, model, capture),
        Window(torch.no_grad()(rollout("validate")), capture=capture),
    )


def train_round(model, world, sensor, explore, config, runners, rng, *, partial_wheel=False):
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
        boot_ego, boot_objects, _, _ = sense(world, plant, sensor[-1], partial_wheel=partial_wheel)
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


def anneal(optimizer, config, fraction, *, round_index=None):
    rate = config.learning_rate * (0.12 + 0.88 * (1.0 + math.cos(math.pi * fraction)) / 2)
    for group in optimizer.param_groups:
        group_rate = rate
        warmup = group.get("bc_warmup_rounds", 0)
        if warmup and round_index is None:
            raise ValueError("BC fine-tuning requires the 1-based training round")
        if warmup and round_index <= warmup:
            group_rate = config.learning_rate * round_index / warmup
        group["lr"] = group_rate * group["lr_factor"] * group.get("kl_scale", 1.0)


def adjust_actor_rate(optimizer, kl):
    # Adam saves the feedback scale and the chosen schedule in its groups
    # so feedback survives a resumed run.
    actor = optimizer.param_groups[0]
    ft = "bc_warmup_rounds" in actor
    factor = 1.0
    if kl > 0.04:
        factor = .8
    elif not ft and kl < .005:
        factor = 1.25
    actor["kl_scale"] = min(1.0 if ft else 4.0, max(0.12, factor * actor.get("kl_scale", 1.0)))


def create_optimizer(model, config, device, *, method=None):
    actor = [p for n, p in model.named_parameters() if not n.startswith("critic.")]
    groups = [dict(params=actor, lr_factor=config.actor_lr_factor),
              dict(params=model.critic.parameters(), lr_factor=1.0)]
    if method in BC_PPO_FT:
        groups[0]["bc_warmup_rounds"] = FT_WARMUP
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
    if isinstance(model, FlyNavCore):
        payload["config"] = asdict(model.config)
    staged = path.with_suffix(".pending")
    torch.save(payload, staged)
    staged.replace(path)
    return path


def train_one(output, method, seed, config, device, graphs, resume, approach_parent=None, *, profile="v1", action_delay_max=None, initial_policy=None):
    torch.manual_seed(seed)
    model = new_model(method).to(device)
    config = method_schedule(method, config)
    optimizer = create_optimizer(model, config, device, method=method)
    folder = output / "train" / method / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    v2_profile = profile == "v2"
    delay_max = (1 if v2_profile else 0) if action_delay_max is None else int(action_delay_max)
    provenance = {}
    reward_options = dict(route_axis=True)
    if v2_profile:
        reward_options.update(
            action_delay_max=delay_max,
            time_cost=REWARD_V2["time"],
            clearance_gain=REWARD_V2["clearance"],
            clearance_margin=REWARD_V2["clearance_margin"],
            failure_penalty=REWARD_V2["failure"],
            velocity_lag_max=REWARD_V2["velocity_lag_max"],
        )
        provenance.update(
            profile="v2",
            action_delay_max=delay_max,
            reward=REWARD_V2,
            curriculum="aligned v2.1 multi-crosser, balanced stage4, KF velocity-lag DR, uncapped validation",
        )
    elif delay_max > 0:
        reward_options["action_delay_max"] = delay_max
        provenance["action_delay_max"] = delay_max
    if method in (*BC_START, RANDINIT):
        if profile != "v2" or initial_policy is None or approach_parent is not None:
            raise ValueError("Supplement training requires the matching initial policy and profile v2")
        initial = torch.load(initial_policy, map_location=device, weights_only=True)
        expected = BC_START[method] + "_bc_only" if method in BC_START else RANDINIT + "_round0"
        if (initial["training"]["method"], initial["training"]["seed"], initial["round_index"],
            initial["architecture"]) != (expected, seed, 0, model.architecture):
            raise ValueError(f"Wrong initial policy for {method}/{seed}")
        model.load_state_dict(initial["model"])
        provenance.update(initialization=expected, initial_checkpoint=str(initial_policy))
        if method in BC_PPO_FT:
            provenance["actor_feedback"] = dict(warmup_rounds=FT_WARMUP, kl_high=.04,
                                                cooling_factor=.8, kl_scale_min=.12, kl_scale_max=1.,
                                                low_kl_recovery=False)
    if method in (*BC_START, RANDINIT, "track_attn_gru_m2"):
        provenance["comparison_group"] = "supplementary_controlled_comparisons"
    prior_interactions, prior_updates = 0, 0
    if approach_parent is not None:
        parent = torch.load(approach_parent, map_location=device, weights_only=True)
        model.load_state_dict(parent["model"])
        prior = parent["training"]
        prior_interactions, prior_updates = prior["environment_steps"], prior["optimizer_steps"]
        reward_options = dict(time_cost=0.14, progress_gain=4.0, route_axis=True)
        provenance = dict(parent=str(approach_parent.resolve()), parent_environment_steps=prior_interactions,
                          parent_optimizer_steps=prior_updates, curriculum="progressive legal final-station approaches", completion_axis="legged start-to-goal, wheel field x",
                          reward=REWARD | dict(time=reward_options["time_cost"], progress=reward_options["progress_gain"]),
                          initialization="continued from the seed-matched scratch run; fresh Adam moments")
    rounds = sorted(folder.glob("round_*.pt")) if resume else []
    if rounds:
        payload = torch.load(rounds[-1], map_location=device, weights_only=True)
        prior = payload["training"]
        if (prior["schedule"] != asdict(config) or prior["reward"] != provenance.get("reward", REWARD)
                or prior.get("parent") != provenance.get("parent")
                or prior.get("initial_checkpoint") != provenance.get("initial_checkpoint")
                or prior.get("actor_feedback") != provenance.get("actor_feedback")
                or prior.get("profile", "v1") != profile
                or prior.get("action_delay_max", 0) != delay_max):
            raise ValueError("The resumed schedule or reward differs from the saved run")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        begin, rows = payload["round_index"], payload["curves"]
        if method in (*BC_START, RANDINIT, "track_attn_gru_m2"):
            # Recover a curve write interrupted immediately after its checkpoint was committed.
            staged_curve = folder / "learning_curve.pending"
            save_json(staged_curve, rows)
            staged_curve.replace(folder / "learning_curve.json")
        log = folder / "ppo.jsonl"
        if method in (*BC_START, RANDINIT, "track_attn_gru_m2") and log.exists():
            kept = []
            for line in log.read_text().splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    break
                if record["round"] <= begin:
                    kept.append(line)
            staged = log.with_suffix(".pending")
            staged.write_text("".join(line + "\n" for line in kept))
            staged.replace(log)
    else:
        begin, rows = 0, []
    cases, rng = validation_suite(config.validation_pairs, v2=v2_profile)
    save_json(output / "validation_manifest.json", dict(seed=VALIDATION_LAYOUT_SEED, cases=cases, profile=profile,
                                                       steps=config.validation_steps, first_episode_only=True))
    val = pack_worlds(cases, rng, config.validation_steps, device, randomized=False,
                      potential_horizon_m=config.potential_horizon_m, timeout_penalty=config.timeout_penalty, **reward_options)
    sensor, exploration = rollout_noise(config.validation_steps, len(cases), device, VALIDATION_LAYOUT_SEED + 7)
    runners = configure_windows(model, optimizer, graphs)
    _, _, validation = runners

    def report(index, stage, loss):
        result = validate(model, validation, val, cases, sensor, exploration, config.rollout_window)
        row = dict(method=method, seed=seed, stage=stage, round=index, loss=loss["loss"] if loss else None, ppo=loss,
                   environment_steps=prior_interactions + index * config.batch * config.steps,
                   optimizer_steps=prior_updates + index * optimizer_steps(config), **result)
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
        layout_index = index if approach_parent is None else 10_000 + index
        specs, rng = curriculum_batch(seed, stage, layout_index, config.batch, v2=v2_profile)
        if approach_parent is not None and stage > 0:
            approach_curriculum(specs, rng, fraction)
        world = pack_worlds(specs, rng, config.steps, device, randomized=True,
                            potential_horizon_m=config.potential_horizon_m, timeout_penalty=config.timeout_penalty, **reward_options)
        noise, explore = rollout_noise(config.steps, config.batch, device, 700_000 + seed * 100 + layout_index)
        anneal(optimizer, config, fraction, round_index=index)
        explore[..., 0] *= 1.35 - 0.35 * fraction
        loss = train_round(model, world, noise, explore, config, runners, rng)
        loss["actor_lr"] = optimizer.param_groups[0]["lr"]
        if method in BC_PPO_FT:
            loss["critic_lr"] = optimizer.param_groups[1]["lr"]
            loss["kl_scale_used"] = optimizer.param_groups[0].get("kl_scale", 1.)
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


def train_egress(output, initial_checkpoint, config, device, graphs, *, partial_wheel=False, bilateral_sweep=False,
                 wide_wheel_domain=False):
    """Offline transfer on synthetic fields using direct reward and delayed wheel response."""
    architecture = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)["architecture"]
    loader = load_core if architecture == FlyNavCore.architecture else load_gru
    if bilateral_sweep and loader is not load_core:
        raise ValueError("Bilateral sweep receptors belong to FlyNavCore")
    model, parent = loader(initial_checkpoint, {"bilateral_sweep":True}) if bilateral_sweep else loader(initial_checkpoint)
    model = model.to(device)
    with torch.no_grad():
        model.log_std.clamp_(min=-0.70)
    optimizer = create_optimizer(model, config, device)
    runners = configure_windows(model, optimizer, graphs, swept_wheel=True, partial_wheel=partial_wheel)
    cases, rng = egress_batch(983, 0, config.validation_pairs * 10, wide_wheel_domain=wide_wheel_domain)
    validation = pack_worlds(cases, rng, config.validation_steps, device, randomized=False, route_axis=True,
                      potential_horizon_m=config.potential_horizon_m, timeout_penalty=config.timeout_penalty, heading_potential=partial_wheel)
    sensor, noise = rollout_noise(config.validation_steps, len(cases), device, 3_960_013)
    legged_cases, legged_rng = validation_suite(config.validation_pairs)
    legged_validation = pack_worlds(legged_cases, legged_rng, config.validation_steps, device, randomized=False, route_axis=True,
                                    potential_horizon_m=config.potential_horizon_m, timeout_penalty=config.timeout_penalty, heading_potential=partial_wheel)
    legged_sensor, legged_noise = rollout_noise(config.validation_steps, len(legged_cases), device, VALIDATION_LAYOUT_SEED+7)
    seed = parent["seed"]
    records = []
    best = None
    output.mkdir(parents=True, exist_ok=True)
    for i in range(config.rounds + 1):
        if i:
            legged = round(0.30 * config.batch)
            stream_offset = 30_000 if wide_wheel_domain else 20_000 if bilateral_sweep else 10_000 if partial_wheel else 0
            layout_round = i + stream_offset
            specs, rng = egress_batch(seed, layout_round, config.batch - legged, exit_approaches=partial_wheel,
                                      wide_wheel_domain=wide_wheel_domain)
            for j, n in enumerate(np.array_split(np.arange(legged), 4)):
                specs.extend(curriculum_batch(seed, j+1, layout_round, len(n))[0])
            world = pack_worlds(specs, rng, config.steps, device, randomized=True,
                                potential_horizon_m=config.potential_horizon_m, timeout_penalty=config.timeout_penalty,
                                route_axis=partial_wheel, heading_potential=partial_wheel)
            observed, sample = rollout_noise(config.steps, config.batch, device, 3_970_000 + layout_round + seed)
            anneal(optimizer, config, (i-1) / max(1, config.rounds-1))
            loss = train_round(model, world, observed, sample, config, runners, rng, partial_wheel=partial_wheel)
            adjust_actor_rate(optimizer, loss["approx_kl"])
            if not math.isfinite(loss["loss"]):
                raise FloatingPointError(f"Nonfinite Go2-W adaptation loss at round {i}")
            with (output/"ppo.jsonl").open("a" if i > 1 else "w", encoding="utf-8") as log:
                log.write(json.dumps(dict(round=i, environment_steps=i*config.steps*config.batch, **loss))+"\n")
        if i % config.validate_every == 0 or i == config.rounds:
            result = validate(model, runners[-1], validation, cases, sensor, noise, config.rollout_window)
            foot = validate(model, runners[-1], legged_validation, legged_cases, legged_sensor, legged_noise,
                            config.rollout_window)
            records.append(dict(round=i, environment_steps=i * config.steps * config.batch, legged=foot, **result))
            score = (foot["passed"] >= records[0]["legged"]["passed"]-2,
                     result["passed"], -result["contacts"], foot["passed"])
            if i and (best is None or score > best[0]):
                best = (score, i, {k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
            print(f"field adaptation round={i} safe={result['passed']}/{result['n']} "
                  f"contacts={result['contacts']}/{result['n']} legged={foot['passed']}/{foot['n']}", flush=True)
            save_json(output / "field_learning_curve.json", records)
    additional = dict(
        parent=str(initial_checkpoint.resolve()), schedule=asdict(config), initial_log_std_floor=-0.70,
        partial_wheel_contours=partial_wheel, heading_aware_reward=partial_wheel,
        short_runway_approaches=partial_wheel, bilateral_sweep=bilateral_sweep, wide_wheel_domain=wide_wheel_domain,
        prior_adaptation_steps=parent.get("egress_adaptation", {}).get("selected_steps", 0),
        environment_steps=config.rounds * config.steps * config.batch,
        optimizer_steps=config.rounds * optimizer_steps(config),
        supervision="Recurrent PPO on synthetic wheeled exits with static geodesic and near-footprint clearance shaping, 30% legged rehearsal",
        selection="Synthetic wheel passes, contacts, and legged passes, preferring a legged validation loss of at most two episodes",
    )
    payload = dict(architecture=model.architecture, parameters=asdict(model.p),
                   **({"config": asdict(model.config)} if isinstance(model, FlyNavCore) else {}))
    for name, index, state in (("budget_final", config.rounds, model.cpu().state_dict()),
                               ("selected", best[1], best[2])):
        torch.save(dict(payload, model=state, training=parent | {"egress_adaptation": dict(additional,
                        selected_round=index, selected_steps=index*config.steps*config.batch)}), output/f"{name}.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bilateral-sweep", action="store_true",
                        help="Wheel adaptation with separate signed fore/aft turning-clearance receptors")
    parser.add_argument("--wide-wheel-domain", action="store_true",
                        help="Sample all rectangle orientations and include complete packets in wheel adaptation")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--models", nargs="+", choices=METHODS, default=DEFAULT_METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--initial-policy", type=Path, help="Seed-matched supplement starting weights")
    parser.add_argument("--approach-parent-dir", type=Path,
                        help="Continue seed-matched scratch policies on progressive legal approaches and full routes")
    parser.add_argument("--validation-route-axis", action="store_true",
                        help="Use the MuJoCo course direction for a separate checkpoint validation")
    parser.add_argument("--validation-checkpoint", type=Path, help="Evaluate one checkpoint on the fixed validation set")
    parser.add_argument("--egress-checkpoint", type=Path, help="Adapt a trained core or GRU to synthetic Go2-W short exits")
    parser.add_argument("--partial-wheel-returns", action="store_true",
                        help="Include partial rectangular contours and displaced scan viewpoints during wheel adaptation")
    parser.add_argument("--profile", choices=("v1", "v2"), default="v1",
                        help="Training environment profile: v1 (frozen Stage-1) or v2 (aligned curriculum, clearance reward, KF velocity-lag & action-delay DR)")
    parser.add_argument("--action-delay-max", type=int, default=None,
                        help="Override max legged action delay ticks (0-2; defaults to 0 for v1 and 1 for v2)")
    parser.add_argument("--eager", action="store_true", help="Use uncaptured PyTorch windows")
    for key, value in asdict(TrainingSchedule()).items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args()
    schedule = TrainingSchedule(**{key: getattr(args, key) for key in asdict(TrainingSchedule())})
    if (schedule.steps % schedule.window or schedule.window % schedule.rollout_window
            or schedule.validation_steps % schedule.rollout_window or schedule.batch % schedule.minibatch_lanes):
        parser.error("Rollout lengths, recurrent chunks and lane minibatches must divide evenly")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    if args.validation_checkpoint is not None:
        payload = torch.load(args.validation_checkpoint, map_location="cpu", weights_only=True)
        loader = load_core if payload["architecture"] == FlyNavCore.architecture else load_gru
        model, _ = loader(args.validation_checkpoint)
        model.to(device)
        cases, rng = validation_suite(schedule.validation_pairs)
        world = pack_worlds(cases, rng, schedule.validation_steps, device, randomized=False,
                            route_axis=args.validation_route_axis)
        sensor, noise = rollout_noise(schedule.validation_steps, len(cases), device, VALIDATION_LAYOUT_SEED + 7)
        runner = Window(torch.no_grad()(lambda *v: rollout_window(model, *v, mode="validate")),
                        capture=device.type == "cuda" and not args.eager)
        result = validate(model, runner, world, cases, sensor, noise, schedule.rollout_window)
        args.output.mkdir(parents=True, exist_ok=True)
        result["completion_axis"] = "legged start-to-goal" if args.validation_route_axis else "registered field x"
        save_json(args.output / "validation_check.json", result)
        print(f"Validation {result['passed']}/{result['n']}, contacts {result['contacts']}/{result['n']}")
        return
    if args.egress_checkpoint is not None:
        train_egress(args.output, args.egress_checkpoint, schedule, device, device.type == "cuda" and not args.eager,
                     partial_wheel=args.partial_wheel_returns or args.wide_wheel_domain,
                     bilateral_sweep=args.bilateral_sweep, wide_wheel_domain=args.wide_wheel_domain)
        return
    for method in args.models:
        seeds = args.seeds[:1] if method in ("flynav_core_u4", "flynav_core_u16") else args.seeds
        for seed in seeds:
            parent = (args.approach_parent_dir / "train" / method / f"seed_{seed}" / "selected.pt"
                      if args.approach_parent_dir else None)
            train_one(args.output, method, seed, schedule, device, device.type == "cuda" and not args.eager,
                      args.resume, parent, profile=args.profile, action_delay_max=args.action_delay_max, initial_policy=args.initial_policy)
            target = args.output / "trained_models" / f"{method}_s{seed}.pt"
            target.parent.mkdir(exist_ok=True)
            staged = target.with_suffix(".pending")
            shutil.copyfile(args.output / "train" / method / f"seed_{seed}" / "selected.pt", staged)
            staged.replace(target)
            save_curves(args.output, method_schedule(method, schedule))
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
