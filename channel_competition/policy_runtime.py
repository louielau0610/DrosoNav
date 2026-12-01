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
    def __init__(self, model, telemetry=True):
        super().__init__()
        self.model = model
        self.activity = ()
        if telemetry:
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


def export_policy(model, path, *, telemetry=True):
    """Export the same policy equation used in training, including its recurrent state."""
    graph = PolicyGraph(model.eval(), telemetry=telemetry).eval()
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


def export_traced_policy(model, path):
    graph = PolicyGraph(model.eval(), telemetry=False).eval()
    inputs = (torch.zeros(1, 13), torch.zeros(1, model.p.object_slots, 13), model.initial(1),
              torch.tensor(model.p.step_s), torch.zeros(1, 1))
    with torch.inference_mode():
        traced = torch.jit.trace(graph, inputs, check_trace=False)
        torch.jit.save(torch.jit.freeze(traced, optimize_numerics=False), str(path))


@lru_cache(maxsize=4)
def _traced_policy(path):
    return torch.jit.load(path, map_location="cpu").eval()


@lru_cache(maxsize=4)
def _openvino_model(path):
    import openvino as ov
    return ov.Core().compile_model(path, "CPU", {
        "INFERENCE_NUM_THREADS": 1, "NUM_STREAMS": 1, "INFERENCE_PRECISION_HINT": "f32",
        "EXECUTION_MODE_HINT": "ACCURACY", "DYNAMIC_QUANTIZATION_GROUP_SIZE": 0, "ENABLE_CPU_PINNING": False,
    })


class PolicyRuntime:
    def __init__(self, path, names, backend="onnxruntime"):
        path = str(Path(path).resolve())
        self.backend = backend
        if backend == "torchscript":
            self.traced = _traced_policy(path)
            return
        if backend == "openvino":
            compiled = _openvino_model(path)
            self.request = compiled.create_infer_request()
            self.inputs = {v.any_name for v in compiled.inputs}
            outputs = [v.any_name for v in compiled.outputs]
            self.input_arrays = {name: self.request.get_tensor(name).data for name in self.inputs}
        elif backend == "onnxruntime":
            from onnxruntime import RunOptions
            self.run_options = RunOptions()
            self.run_options.only_execute_path_to_fetches = True
            self.session = _session(path)
            self.inputs = {v.name for v in self.session.get_inputs()}
            outputs = [v.name for v in self.session.get_outputs()]
        else:
            raise ValueError(f"Unknown ONNX CPU backend {backend}")
        self.state_count = len(names)
        self.motor_and_state = outputs[:1 + self.state_count]
        self.activities = outputs[1 + self.state_count:]
        self.keys = ("ego", "objects", *(f"prior_{name}" for name in names), "dt", "intent_noise")

    def step(self, ego, objects, state, dt, noise, activities=None):
        if self.backend == "torchscript":
            command, *updated = self.traced(ego, objects, state, torch.as_tensor(dt, dtype=ego.dtype), noise)
            return command, tuple(updated), {}
        values = (ego.numpy(), objects.numpy(), *(t.numpy() for t in state), np.float32(dt), noise.numpy())
        feed = {k: np.asarray(v) for k, v in zip(self.keys, values) if k in self.inputs}
        recorded = self.activities if activities is None else [k for k in activities if k in self.activities]
        names = self.motor_and_state + recorded
        if self.backend == "openvino":
            for name, value in feed.items():
                np.copyto(self.input_arrays[name], value)
            outputs = self.request.infer(share_outputs=True)
            # The next inference reuses this request's storage. Recurrent state
            # must own the values returned to the caller.
            selected = [outputs[name].copy() for name in names]
        else:
            selected = self.session.run(names, feed, self.run_options)
        action, *result = map(torch.from_numpy, selected)
        return action, tuple(result[:self.state_count]), dict(zip(recorded, result[self.state_count:]))


@torch.inference_mode()
def measure_policy(model, graph, observations, backend="onnxruntime"):
    """Time only the recurrent model on archived, causal physical observations."""
    manifest = json.loads(observations.read_text(encoding="utf-8"))
    runtime = PolicyRuntime(graph, model.recurrent_state_names, backend)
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
                _, state, _ = runtime.step(ego[:1], objects[:1], state, model.p.step_s, torch.zeros(1, 1), ())
        state = initial
        for i in range(len(trace)):
            start = perf_counter()
            noise = torch.randn((1, 1), generator=generator)
            _, state, _ = runtime.step(ego[i:i + 1], objects[i:i + 1], state, model.p.step_s, noise, ())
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
    parser.add_argument("--motor-only", action="store_true", help="Export only commands and recurrent state")
    parser.add_argument("--backend", choices=("onnxruntime", "openvino"), default="onnxruntime")
    args = parser.parse_args()
    from channel_competition.flynav_core import load_core
    from common.experiment import save_json

    torch.set_num_threads(1)
    model, _ = load_core(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_policy(model, args.output, telemetry=not args.motor_only)
    if args.observations:
        result = dict(measure_policy(model, args.output, args.observations, args.backend), backend=args.backend)
        save_json(args.output.with_suffix(".json"), result)
        print(result)


if __name__ == "__main__":
    main()
