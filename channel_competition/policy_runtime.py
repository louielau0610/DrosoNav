"""Export the trained single-tick policy graph and run it on one CPU thread."""

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn


CORE_ACTIVITY = (
    "local_goal_population", "local_goal_direction", "local_goal_resultant", "covariance_lateral",
    "wall_progress_hold", "intent", "release_gate", "yield_trigger", "yield_memory",
    "upstream_withdrawal", "upstream_withdrawal_by_track", "track_across_m", "track_normal_x",
    "stopping_room_m", "fast_pass_lateness_m", "native_forward", "motor_logits",
)


class PolicyGraph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.activity = CORE_ACTIVITY if "intent" in model.recurrent_state_names else ("motor_logits",)

    def forward(self, ego, objects, state, dt, intent_noise):
        mean, _, updated, trace = self.model.policy(
            ego, objects, state, dt, with_value=False, intent_noise=intent_noise
        )
        return (self.model.decode(mean), *updated, *(trace[k] for k in self.activity))


def _sinc(graph, x):
    def constant(value):
        return graph.op("Constant", value_t=torch.tensor(value))

    angle = graph.op("Mul", x, constant(math.pi))
    zero = graph.op("Equal", angle, constant(0.0))
    denominator = graph.op("Where", zero, constant(1.0), angle)
    return graph.op("Where", zero, constant(1.0), graph.op("Div", graph.op("Sin", angle), denominator))


def _expm1(graph, x):
    return graph.op("Sub", graph.op("Exp", x), graph.op("Constant", value_t=torch.tensor(1.0)))


def _sinh(graph, x):
    return graph.op("Sinh", x)


def export_policy(model, path):
    """Export the same policy equation used in training, including its recurrent state."""
    graph = PolicyGraph(model.eval()).eval()
    state = model.initial(1)
    names = model.recurrent_state_names
    inputs = ("ego", "objects", *(f"prior_{name}" for name in names), "dt", "intent_noise")
    outputs = ("command", *(f"next_{name}" for name in names), *graph.activity)
    symbols = {"aten::sinc": _sinc, "aten::expm1": _expm1, "aten::sinh": _sinh}
    for name, handler in symbols.items():
        torch.onnx.register_custom_op_symbolic(name, handler, 18)
    try:
        with torch.no_grad():
            torch.onnx.export(
                graph,
                (torch.zeros(1, 13), torch.zeros(1, model.p.object_slots, 13), state,
                 torch.tensor(model.p.step_s), torch.zeros(1, 1)),
                str(path), opset_version=18, dynamo=False, input_names=inputs, output_names=outputs,
            )
    finally:
        for name in symbols:
            torch.onnx.unregister_custom_op_symbolic(name, 18)


@lru_cache(maxsize=4)
def _session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])


class PolicyRuntime:
    def __init__(self, path, names):
        self.session = _session(str(Path(path).resolve()))
        self.state_count = len(names)
        self.inputs = {v.name for v in self.session.get_inputs()}
        self.activities = [v.name for v in self.session.get_outputs()][1 + self.state_count:]
        self.keys = ("ego", "objects", *(f"prior_{name}" for name in names), "dt", "intent_noise")

    def step(self, ego, objects, state, dt, noise):
        values = (ego.numpy(), objects.numpy(), *(t.numpy() for t in state), np.float32(dt), noise.numpy())
        feed = {k: np.asarray(v) for k, v in zip(self.keys, values) if k in self.inputs}
        action, *result = map(torch.from_numpy, self.session.run(None, feed))
        return action, tuple(result[:self.state_count]), dict(zip(self.activities, result[self.state_count:]))


@torch.inference_mode()
def measure_policy(model, graph, observations):
    """Time only the recurrent model on archived, causal physical observations."""
    manifest = json.loads(observations.read_text(encoding="utf-8"))
    runtime = PolicyRuntime(graph, model.recurrent_state_names)
    durations = []
    for episode in manifest["episodes"]:
        trace = json.loads(Path(episode["neural_trace"]).read_text(encoding="utf-8"))
        ego = torch.tensor([row["observation"] for row in trace])
        objects = torch.tensor([row["objects"] for row in trace])
        generator = torch.Generator().manual_seed(episode["intent_seed"])
        initial = model.initial(1)
        state = initial
        if not durations:
            for _ in range(48):
                _, state, _ = runtime.step(ego[:1], objects[:1], state, model.p.step_s, torch.zeros(1, 1))
        state = initial
        for i in range(len(trace)):
            start = perf_counter()
            noise = torch.randn((1, 1), generator=generator)
            _, state, _ = runtime.step(ego[i:i + 1], objects[i:i + 1], state, model.p.step_s, noise)
            durations.append((perf_counter() - start) * 1000.0)
    return dict(
        n=len(durations), mean_ms=float(np.mean(durations)), median_ms=float(np.median(durations)),
        p95_ms=float(np.quantile(durations, 0.95)), source=str(observations.resolve()),
        scope="Single-thread batch-one CPU inference on causal observations from autonomous physical episodes",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--observations", type=Path, help="Single-controller CPU timing trace summary")
    args = parser.parse_args()
    from channel_competition.flynav_core import load_core
    from common.experiment import save_json

    torch.set_num_threads(1)
    model, _ = load_core(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_policy(model, args.output)
    if args.observations:
        result = measure_policy(model, args.output, args.observations)
        save_json(args.output.with_suffix(".json"), result)
        print(result)


if __name__ == "__main__":
    main()
