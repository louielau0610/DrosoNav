"""v37 sensor encoding, checkpoint loading and recurrent navigation interface."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "models" / "v37.pt"


@dataclass
class BioParameters:
    units: int = 32
    hidden: int = 64
    step_s: float = 0.1
    object_slots: int = 8
    forward_limit_mps: float = 0.9
    reverse_limit_mps: float = 0.25
    turn_limit_rps: float = 1.1
    multiscale_goal: bool = True
    raw_tracks: bool = True
    activation: str = "rectified"
    circuit_version: int = 3


def encode_observation(pose, twist, goal, limits, objects, previous, heading_std):
    """Encode goal, proprioception and measured box geometry in the robot frame."""
    reference = pose[:, 2]
    c, s = reference.cos(), reference.sin()

    def rotate(v):
        return torch.stack(
            (
                v[..., 0] * c[:, None] + v[..., 1] * s[:, None],
                -v[..., 0] * s[:, None] + v[..., 1] * c[:, None],
            ),
            -1,
        )

    delta = rotate((goal[:, :2] - pose[:, :2])[:, None])[:, 0]
    scaled_goal = torch.asinh(delta / 0.1) / 3.0
    heading = pose[:, 2]
    ego = torch.stack(
        (
            scaled_goal[:, 0],
            scaled_goal[:, 1],
            heading.sin(),
            heading.cos(),
            twist[:, 0] / 0.75,
            twist[:, 1] / 1.1,
            previous[:, 0] / 0.75,
            previous[:, 1] / 1.1,
            heading_std,
            (limits[:, 3] - pose[:, 1]) / 3.0,
            (pose[:, 1] - limits[:, 2]) / 3.0,
            (pose[:, 0] - limits[:, 0]) / 10.0,
            (limits[:, 1] - pose[:, 0]) / 10.0,
        ),
        -1,
    )
    relative = rotate(objects[..., :2] - pose[:, None, :2]) / 4.0
    velocity = rotate(objects[..., 2:4]) / 1.2
    angle = objects[..., 10] - reference[:, None]
    obj = torch.cat(
        (
            relative,
            velocity,
            objects[..., 4:5],
            objects[..., 5:6] / 2.0,
            objects[..., 6:10],
            (2 * angle).sin()[..., None],
            (2 * angle).cos()[..., None],
        ),
        -1,
    )
    obj = obj * objects[..., 7:8]
    bounded = obj.clamp(-4.0, 4.0)
    # Measured obstacle extents are in metres, including long walls.
    bounded = torch.cat(
        (bounded[..., :4], obj[..., 4:5], bounded[..., 5:8], obj[..., 8:10], bounded[..., 10:]), -1
    )
    return ego.clamp(-4.0, 4.0), bounded


@lru_cache(maxsize=4)
def single_observation_encoder(slots):
    """Trace the shared causal encoder once for the fixed batch-one CPU input shapes."""
    shapes = ((1, 3), (1, 2), (1, 3), (1, 4), (1, slots, 11), (1, 2), (1,))
    return torch.jit.trace(encode_observation, tuple(torch.zeros(shape) for shape in shapes), check_trace=False)


def model_from_checkpoint(payload):
    from channel_competition.passage_recovery import FlyPassageRecoveryNetwork

    if payload["architecture"] != FlyPassageRecoveryNetwork.architecture:
        raise ValueError("Expected a v37 passage recovery checkpoint")
    model = FlyPassageRecoveryNetwork(BioParameters(**payload["parameters"]))
    model.load_state_dict(payload["model"])
    return model


class BioNavigator:
    """Simulation adapter. All conditional labels below are reporting only."""

    direct_motor = True

    def __init__(self, course, checkpoint=DEFAULT_CHECKPOINT, intent_seed=0):
        torch.set_num_threads(1)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.setup(course, model_from_checkpoint(payload).eval(), checkpoint, payload.get("training", {}), intent_seed)

    def setup(self, course, model, checkpoint, training, intent_seed):
        self.model = model
        self.region_readout = None
        self.training = training
        self.course, self.checkpoint = course, str(checkpoint)
        self.state = self.model.initial(1)
        self.encode = single_observation_encoder(model.p.object_slots)
        self.intent_generator = None if intent_seed is None else torch.Generator().manual_seed(intent_seed)
        self.previous = np.zeros(2)
        self.last_step = None
        self.trace = []
        self.trace_activity = None
        self.update_steps = round(self.model.p.step_s / 0.02)
        self.mode, self.switches, self.updates = 0, 0, 0

    def observation(self, pose, twist, variance, tracks, step):
        objects = np.zeros((self.model.p.object_slots, 11), dtype=np.float32)
        observed = []
        for identity, track in tracks.tracks.items():
            age = max(0.0, (step - track["step"]) * 0.02)
            x, cov = (track["x"], track["p"]) if self.model.p.raw_tracks else tracks.predict(track, age)
            observed.append((np.linalg.norm(x[:2] - pose[:2]), identity, x, age, cov, track["radius"]))
        selected = sorted(observed, key=lambda q: q[0])[: len(objects)]
        self.slot_identities = [item[1] for item in selected]
        for j, (_, identity, x, age, cov, radius) in enumerate(selected):
            velocity = tracks.tracks[identity].get("observed_velocity", x[2:4])
            objects[j, :8] = [
                *x[:2],
                *velocity,
                radius,
                age,
                np.sqrt(max(0.0, np.linalg.eigvalsh(cov[:2, :2])[-1])),
                1.0,
            ]
            track = tracks.tracks[identity]
            objects[j, 8:] = [*track["half_size"], track["yaw"]]

        def tensor(x):
            return torch.as_tensor(np.asarray(x), dtype=torch.float32)[None]

        ego, encoded = self.encode(
            tensor(pose),
            tensor(twist),
            tensor(self.course.goal),
            tensor(self.course.limits),
            tensor(objects),
            tensor(self.previous),
            tensor(np.sqrt(variance)).reshape(1),
        )
        keys = encoded.new_zeros((1, len(objects), 1))
        keys[0, : len(selected), 0] = encoded.new_tensor(self.slot_identities)
        encoded = torch.cat((encoded, keys), dim=-1)
        return ego, encoded

    def policy_step(self, pose, ego, objects, state, dt, generator):
        command, state, neural = self.model.step(ego, objects, state, dt, generator=generator)
        if self.region_readout is not None:
            native = neural["motor_logits"]
            position = torch.as_tensor(pose, dtype=ego.dtype, device=ego.device).reshape(-1, 3)
            logits = self.region_readout(position, ego, objects, native)
            command = self.model.decode(logits)
            neural.update(native_motor_logits=native, motor_logits=logits)
        return command, state, neural

    @torch.no_grad()
    def command(self, pose, twist, variance, tracks, step):
        if self.last_step is None or step - self.last_step >= self.update_steps:
            decision_start = perf_counter()
            ego, objects = self.observation(pose, twist, variance, tracks, step)
            dt = self.model.p.step_s if self.last_step is None else (step - self.last_step) * 0.02
            started = perf_counter()
            command, self.state, neural = self.policy_step(
                pose, ego, objects, self.state, dt, self.intent_generator
            )
            finished = perf_counter()
            decision_ms = (finished - decision_start) * 1000.0
            policy_ms = (finished - started) * 1000.0
            self.previous = command[0].numpy().copy()
            self.last_step = step
            self.updates += 1
            self.trace.append(
                dict(
                    time_s=step * 0.02,
                    observation=ego[0].tolist(),
                    objects=objects[0].tolist(),
                    object_identities=list(self.slot_identities),
                    command=self.previous.tolist(),
                    decision_ms=decision_ms,
                    policy_ms=policy_ms,
                    **{k: v[0].tolist() for k, v in neural.items()
                       if self.trace_activity is None or k in self.trace_activity},
                )
            )
        # Diagnostics never feed back into the command or neural state.
        old_mode = self.mode
        v, w = self.previous
        self.mode = (
            4
            if np.linalg.norm(pose[:2] - self.course.goal[:2]) < 0.35
            else 5
            if v < -0.04
            else 0
            if abs(v) < 0.04
            else 2
            if w > 0.1
            else 3
            if w < -0.1
            else 1
        )
        self.switches += int(self.mode != old_mode)
        return self.previous.copy()

    def budget(self):
        return dict(
            **self.model.budget(),
            checkpoint=self.checkpoint,
            training=self.training,
            neural_updates=self.updates,
            public_planner_calls=0,
            sampling_mode="deployment",
        )
