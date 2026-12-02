"""CPU decision replay, operation accounting and frozen-MPPI numerical comparison."""
import argparse
import json
import os
import tracemalloc
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
import torch
from torch import nn

from channel_competition.classical_navigation import ClassicalNavigator
from channel_competition.flynav_core import load_core
from channel_competition.gru_navigation import load_gru
from channel_competition.paper_benchmark import benchmark_suite
from channel_competition.policy_runtime import PolicyGraph, _openvino_model
from common.experiment import save_json
from common.go2.geometry import FOOTPRINT

ROOT = Path("runs/rss_supplement/local_audit")
MODELS = Path("channel_competition/models/flynav_core")
PARAMETERS = json.loads((MODELS.parent / "dynamic_mppi_parameters.json").read_text())
PILOT = Path("runs/paper_v3/latency_pilot24_pinned")
SEGMENTS = 44  # 6 m of 0.15 m grid edges, plus start and goal connectors


class RolloutScore(nn.Module):
    """Fixed-horizon batched body response, SAT gaps and continuous path projection."""
    def __init__(self, nav):
        super().__init__()
        self.register_buffer("response", torch.from_numpy(nav.response.copy()))
        self.dt = nav.p.step_s
        self.margin = nav.p.margin_m
        self.goal_weight = nav.p.mppi_goal_weight
        self.obstacle_weight = nav.p.mppi_obstacle_weight

    def forward(self, controls, pose, twist, boxes, goal, limits, route, total, has_route, previous):
        v = torch.stack((twist[0], twist[1], twist[0]*0)).expand(controls.shape[0], -1)
        forward, turn = controls.unbind(-1)
        curved = (forward / .1).tanh()
        terms = [forward, turn, curved, forward * turn, torch.ones_like(turn)]
        if self.response.shape[1] == 9:
            terms.append(curved.square())
        features = torch.stack(terms, -1)
        history = []
        for i in range(controls.shape[1]):
            v = torch.cat((v, features[:, i]), -1) @ self.response.T
            history.append(v)
        vx, w, vy = torch.stack(history, 1).unbind(-1)
        yaw = pose[2] + torch.cumsum(self.dt * w, 1)
        mid = yaw - .5 * self.dt * w
        x = pose[0] + torch.cumsum(self.dt * (vx*mid.cos() - vy*mid.sin()), 1)
        y = pose[1] + torch.cumsum(self.dt * (vx*mid.sin() + vy*mid.cos()), 1)
        a, b = float(FOOTPRINT[0]), float(FOOTPRINT[1])
        c, s = yaw.cos(), yaw.sin()
        ex, ey = a*c.abs()+b*s.abs(), a*s.abs()+b*c.abs()
        boundary = torch.stack((x-ex-limits[0], limits[1]-x-ex, y-ey-limits[2], limits[3]-y-ey), -1).amin(-1)
        bx, by, hx, hy, angle, ux, uy, age = boxes.unbind(1)
        future = self.dt * torch.arange(1, controls.shape[1]+1, dtype=x.dtype)[:, None] + age
        dx = bx + ux * future - x.unsqueeze(-1)
        dy = by + uy * future - y.unsqueeze(-1)
        ca, sa = (angle-yaw.unsqueeze(-1)).cos().abs(), (angle-yaw.unsqueeze(-1)).sin().abs()
        co, so = angle.cos(), angle.sin()
        c, s = c.unsqueeze(-1), s.unsqueeze(-1)
        sat = torch.stack(((dx*c+dy*s).abs()-a-(hx*ca+hy*sa),
                           (dy*c-dx*s).abs()-b-(hx*sa+hy*ca),
                           (dx*co+dy*so).abs()-hx-(a*ca+b*sa),
                           (dy*co-dx*so).abs()-hy-(a*sa+b*ca)), -1)
        gap = torch.minimum(boundary, sat.amax(-1).amin(-1))
        dist = ((x-goal[0]).square() + (y-goal[1]).square()).sqrt()
        start_dist = (pose[:2]-goal).square().sum().sqrt()
        obstacle = (8 * (-(gap-self.margin).clamp_min(-.1)/.18).exp()
                    + 1000 * (gap < self.margin).to(gap.dtype) + 200 * (self.margin-gap).clamp_min(0.))
        prior = torch.cat((previous.expand(controls.shape[0], 1, 2), controls[:, :-1]), 1)
        running = self.obstacle_weight*obstacle + .15*(controls-prior).square().sum(-1)
        running = running + 2*(-dist/.4).exp()*(vx.square()+vy.square())
        # Append the initial pose so it receives the identical path projection.
        query = torch.cat((torch.stack((x, y), -1).reshape(-1, 2), pose[:2].view(1, 2)), 0)
        ox, oy, sx, sy, span, arc, pad = route.unbind(-1)
        px, py = query[:, :1]-ox, query[:, 1:]-oy
        phase = ((px*sx + py*sy)/span.square()).clamp(0., 1.)
        distance2 = (px-phase*sx).square() + (py-phase*sy).square() + pad
        index = distance2.argmin(1, keepdim=True)
        cross = distance2.gather(1, index)[:-1].reshape_as(x).sqrt()
        along = arc + phase * span
        remaining = total - along.gather(1, index).flatten()
        progress = remaining[:-1].reshape_as(x)-remaining[-1]
        prog = torch.where(has_route, 2*progress + 8*cross.square(), 2*(dist-start_dist))
        terminal = torch.where(has_route, 10*progress[:, -1]+8*cross[:, -1].square(), 10*(dist[:, -1]-start_dist))
        costs = self.dt * (running+self.goal_weight*prog).sum(1) + self.goal_weight*terminal
        return gap, costs


def pack(nav, controls, pose, twist, boxes):
    padded = np.zeros((nav.p.object_slots, 8))
    padded[:, 0] = 1e4
    padded[:len(boxes)] = boxes
    path = np.zeros((SEGMENTS, 7))
    path[:, 4] = 1.
    path[:, 6] = 1e10
    total = 0.
    if nav.route is not None:
        segments = np.diff(nav.route, axis=0)
        span = np.linalg.norm(segments, axis=1)
        arc = np.r_[0., span.cumsum()]
        keep = arc[:-1] < 6.
        n = keep.sum()
        path[:n, :6] = np.column_stack((nav.route[:-1], segments, span, arc[:-1]))[keep]
        path[:n, 6] = 0.
        total = arc[-1]
    return tuple(np.asarray(v) for v in (controls, pose, twist, padded, nav.course.goal[:2], nav.course.limits,
                                          path, total, nav.route is not None, nav.previous))


@lru_cache(maxsize=12)
def kernel(engine, count):
    import warnings
    nav = ClassicalNavigator(SimpleNamespace(goal=np.zeros(3), limits=[-2.,12.,-3.,3.]), "mppi", parameters=PARAMETERS)
    inputs = pack(nav, np.zeros((count, nav.p.mppi_horizon_steps, 2)), np.zeros(3), np.zeros(2), np.empty((0, 8)))
    fp32 = engine == "openvino"
    def tensors(values):
        return tuple(torch.from_numpy(v).to(torch.bool if v.dtype == bool else
                                           torch.float32 if fp32 else torch.float64) for v in values)
    model = RolloutScore(nav).eval()
    graph = model.float() if fp32 else model.double()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        if fp32:
            directory = ROOT / "compute_graphs"
            directory.mkdir(exist_ok=True, parents=True)
            path = directory / f"mppi_{count}.onnx"
            torch.onnx.export(graph, tensors(inputs), str(path), dynamo=False, opset_version=18,
                              input_names=[f"arg{i}" for i in range(len(inputs))], output_names=["gap","cost"])
            compiled = _openvino_model(str(path))
            request = compiled.create_infer_request()
            def run(values):
                data = {f"arg{i}": v.astype(bool if v.dtype == bool else np.float32, copy=False)
                        for i,v in enumerate(values)}
                out = request.infer(data, share_outputs=True)
                return out["gap"].copy(), out["cost"].astype(float)
        else:
            module = torch.jit.freeze(torch.jit.trace(graph, tensors(inputs), check_trace=False))
            def run(values):
                return tuple(x.numpy() for x in module(*tensors(values)))
    return run


class CompiledMPPI(ClassicalNavigator):
    """Keep A*, observation processing, random draws and importance updates identical."""
    def __init__(self, *args, engine, **kwargs):
        super().__init__(*args, **kwargs)
        self.engine = engine

    def rollout(self, pose, twist, commands, boxes, predict_motion=False):
        gap, self.cost = kernel(self.engine, len(commands))(pack(self, commands, pose, twist, boxes))
        return None, None, gap

    def trajectory_cost(self, pose, commands, positions, velocities, gaps):
        return self.cost


def pilot_state(case):
    path = next((PILOT / "astar_dynamic_mppi" / case["spec"]["name"]).glob("*_neural.json"))
    rows = json.loads(path.read_text())
    index = len(rows) // 2
    row = rows[index]
    course = SimpleNamespace(goal=np.array(case["spec"]["goal"]), limits=np.array(case["spec"]["limits"]))
    return course, np.asarray(row["observed_pose"]), np.asarray(row["measured_twist"]), np.asarray(
        row["boxes"]).reshape(-1,8), np.asarray(row["route"]) if row["route"] is not None else None, np.array(rows[index-1]["command"])


def equivalence(cases, engine):
    results = []
    for case in cases:
        course, pose, twist, boxes, route, previous = pilot_state(case)
        for k in (64,384):
            opts = dict(parameters=PARAMETERS | dict(mppi_samples=k), seed=case["seed"])
            reference = ClassicalNavigator(course, "mppi", **opts)
            variant = CompiledMPPI(course, "mppi", engine=engine, **opts)
            gaps, scores, batches = [], [], []
            # Record both iterations as well as the final envelope check.
            roll, score = reference.rollout, reference.trajectory_cost
            def record_roll(*args):
                out = roll(*args)
                batches.append(args[2].copy())
                gaps.append(out[2])
                return out
            def record_cost(*args):
                out = score(*args)
                scores.append(out.copy())
                return out
            reference.rollout, reference.trajectory_cost = record_roll, record_cost
            reference.route = variant.route = route
            reference.previous = variant.previous = previous
            reference.sequence[:] = variant.sequence[:] = previous
            action, _ = reference.mppi(pose,twist,boxes)
            # Compare individual kernels at identical controls separately from end-to-end propagation.
            gap_error = score_error = rounding_floor = 0.
            for i, controls in enumerate(batches[:-1]):
                observed, costs = kernel(engine,k)(pack(variant,controls,pose,twist,boxes))
                gap_error = max(gap_error, float(abs(observed-gaps[i]).max()))
                score_error = max(score_error, float(abs(costs-scores[i]).max()))
                rounding_floor = max(rounding_floor, float(abs(scores[i].astype(np.float32).astype(float)-scores[i]).max()))
            other, _ = variant.mppi(pose,twist,boxes)
            results.append(dict(case=case["spec"]["name"], k=k, gap=gap_error, score=score_error,
                                action=float(abs(action-other).max()), fp32_score_rounding_floor=rounding_floor))
    return dict(cases=results, max_abs={key:max(r[key] for r in results) for key in ("gap","score","action")})


def neural_counts(names=("flynav_core","gru_matched","gru_large"), models=None):
    from torch.utils.flop_counter import FlopCounterMode
    from torch.utils._python_dispatch import TorchDispatchMode
    results = {}
    for name in names:
        model, _ = (load_core if name.startswith("flynav_core") else load_gru)((models or MODELS)/f"{name}_s101.pt")
        state = model.initial(1)
        inputs = (torch.zeros(1,13),torch.zeros(1,8,13),state,torch.tensor(.1),torch.zeros(1,1))
        counts = Counter()
        class OperatorCount(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                op = func._schema.name.split("::")[-1]
                if isinstance(out,torch.Tensor) and out.is_floating_point():
                    n = out.numel()
                    if op in ("add","add_","mul","mul_","div","sub","rsub","neg","lerp"):
                        counts["scalar_arithmetic"] += n * (3 if op=="lerp" else 1)
                    elif op in ("mean","sum"):
                        counts["scalar_arithmetic"] += args[0].numel() - (0 if op=="mean" else n)
                    elif op == "linalg_vector_norm":
                        counts["scalar_arithmetic"] += 2*args[0].numel()-n
                        counts["sqrt"] += n
                    elif op == "_softmax":
                        counts["scalar_arithmetic"] += 3*n-n//args[0].shape[args[1]]
                        counts["exp"] += n
                    elif op in ("atan2","elu","exp","expm1","pow","cos","sin","sinc","sinh","tanh","tanh_",
                                "sigmoid","sigmoid_","softplus","sqrt","abs","sign","relu"):
                        counts[op.rstrip("_")] += n
                    elif op == "addmm":
                        counts["bias_add"] += n
                return out
        with torch.no_grad(), OperatorCount(), FlopCounterMode(display=False) as counter:
            PolicyGraph(model, telemetry=False)(*inputs)
        flops = counter.get_total_flops()
        results[name] = dict(matrix_flops=flops, macs=flops//2, scalar_operations=dict(counts),
                             total_under_scalar_convention=flops+sum(counts.values()),
                             parameter_bytes=sum(p.numel()*p.element_size() for n,p in model.named_parameters()
                                                 if n!="log_std" and not n.startswith("critic.")),
                             buffer_bytes=sum(p.numel()*p.element_size() for p in model.buffers()),
                             state_bytes=sum(v.numel()*v.element_size() for v in state))
    return results


def counted_classical():
    """Instrument a private in-memory copy of the frozen NumPy expressions.

    Element counts use runtime broadcast shapes. Integer-only operations, comparisons,
    clipping, indexing, random number generation, copies and heap operations are excluded.
    Transcendentals count as one named scalar primitive each. Matmul uses two FLOPs/MAC.
    """
    import ast
    import inspect
    import operator
    import channel_competition.classical_navigation as classical
    from common.go2.geometry import footprint_boundary_clearance
    ledger = Counter()
    work = Counter()
    ops = {n:getattr(operator,k) for n,k in (("Add","add"),("Sub","sub"),("Mult","mul"),("Div","truediv"),
           ("Pow","pow"),("MatMult","matmul"),("USub","neg"),("IAdd","iadd"),("ISub","isub"),("IDiv","itruediv"))}

    def binary(name, section, left, right=None):
        op = ops[name]
        out = op(left) if right is None else op(left,right)
        if isinstance(out,(np.ndarray,np.floating,float)) and np.asarray(out).dtype.kind=="f":
            n = np.size(out)
            if name=="MatMult":
                n *= 2 * left.shape[-1]
            ledger[section, name.lstrip("I")] += n
        return out

    def call(name, section, function, *args, **kwargs):
        out = function(*args, **kwargs)
        if name=="closed.add":
            work["astar_expansions"] += 1
        if name=="observed_route":
            work["replans"] += 1
        if name=="rectangle_gaps":
            work["sat_poses"] += len(args[0])
            work["sat_box_tests"] += len(args[0])*len(args[1])
        if name=="route_distance":
            work["projection_queries"] += args[0].size // 2
        short = name.rsplit(".",1)[-1]
        if short not in ("abs","cos","sin","exp","tanh","sqrt","hypot","norm","diff","sum",
                         "cumsum","einsum","arange","mean","heappush","heappop"):
            return out
        if short.startswith("heap"):
            work[short] += 1
            return out
        if np.asarray(out).dtype.kind != "f":
            return out
        n = np.size(out)
        if short == "norm":
            ledger[section,"Mult"] += np.size(args[0])
            ledger[section,"Add"] += np.size(args[0])-n
            short = "sqrt"
        elif short in ("sum","mean","cumsum"):
            arr = args[0] if name.startswith("np.") else function.__self__
            if short=="cumsum":
                n = n-1
            else:
                if short=="mean":
                    ledger[section,"Div"] += n
                n = np.size(arr)-n
            short = "Add"
        elif short=="einsum":  # k,kta->ta
            ledger[section,"Mult"] += args[2].size
            n = args[2].size-n
            short = "Add"
        elif short=="arange":
            # Grid coordinate generation as start + index * step for each cell.
            n *= 2
        ledger[section,short] += n
        return out

    class Instrument(ast.NodeTransformer):
        section = ""
        def visit_FunctionDef(self,node):
            before = self.section
            self.section = node.name if node.name!="cell" else "observed_route"
            self.generic_visit(node)
            self.section = before
            return node
        def invoke(self,name,args,keywords=()):
            return ast.Call(ast.Name(name,ast.Load()),args,list(keywords))
        def visit_BinOp(self,node):
            self.generic_visit(node)
            name = type(node.op).__name__
            if name not in ops:
                return node
            return self.invoke("binary",[ast.Constant(name),ast.Constant(self.section),node.left,node.right])
        def visit_UnaryOp(self,node):
            self.generic_visit(node)
            if isinstance(node.op,ast.USub):
                return self.invoke("binary",[ast.Constant("USub"),ast.Constant(self.section),node.operand])
            return node
        def visit_AugAssign(self,node):
            self.generic_visit(node)
            name = "I"+type(node.op).__name__
            if name in ops:
                lhs = ast.parse(ast.unparse(node.target),mode="eval").body
                return ast.Assign([node.target], self.invoke("binary",[ast.Constant(name),ast.Constant(self.section),lhs,node.value]))
            return node
        def visit_Call(self,node):
            name = ast.unparse(node.func)
            self.generic_visit(node)
            short = name.rsplit(".",1)[-1]
            if short in {"observed_route","rectangle_gaps","route_distance","abs","cos","sin","exp","tanh","sqrt",
                         "hypot","norm","diff","sum","cumsum","einsum","arange","mean","heappush","heappop"} or name=="closed.add":
                return self.invoke("count_call",[ast.Constant(name),ast.Constant(self.section),node.func,*node.args],node.keywords)
            return node
    # Only instrument the methods used here; the live control and timing classes stay frozen.
    names = ("forecast_boxes","rectangle_gaps","observed_route","ClassicalNavigator")
    source = "\n".join(inspect.getsource(f) for f in (footprint_boundary_clearance,*(getattr(classical,n) for n in names)))
    tree = ast.fix_missing_locations(Instrument().visit(ast.parse(source)))
    namespace = dict(vars(classical), binary=binary, count_call=call)
    exec(compile(tree, "<operation census>", "exec"), namespace)
    return namespace, ledger, work


def classical_counts(cases, all_slots=False):
    import channel_competition.classical_navigation as classical
    namespace, ledger, work = counted_classical()
    result = {}
    for k in (64,384):
        samples = []
        for case in cases:
            name = case["spec"]["name"]
            trace = json.loads(next((PILOT/"astar_dynamic_mppi"/name).glob("*_neural.json")).read_text())
            # Five successive decisions are one full A* replan cycle.
            index = (len(trace)//2//5)*5
            course = SimpleNamespace(goal=np.asarray(case["spec"]["goal"]), limits=case["spec"]["limits"])
            opts = dict(parameters=PARAMETERS|dict(mppi_samples=k),seed=case["seed"])
            nav = namespace["ClassicalNavigator"](course,"mppi",**opts)
            nav.previous[:] = trace[max(0,index-1)]["command"]
            nav.sequence[:] = nav.previous
            ledger.clear()
            work.clear()
            active = []
            for j,row in enumerate(trace[index:index+5]):
                pose,twist = np.array(row["observed_pose"]),np.array(row["measured_twist"])
                boxes = np.array(row["observed_boxes"]).reshape(-1,8)
                if all_slots and len(boxes) < nav.p.object_slots:
                    extra = np.repeat(boxes[:1],nav.p.object_slots-len(boxes),axis=0) if len(boxes) else np.tile(
                        [1e4,1e4,.1,.1,0.,0.,0.,0.], (nav.p.object_slots,1))
                    boxes = np.vstack((boxes,extra))
                active.append(len(boxes))
                boxes = namespace["forecast_boxes"](boxes,0.)
                if j==0:
                    nav.route = namespace["observed_route"](pose[:2],course.goal[:2],boxes,course.limits,
                                                           nav.p.route_resolution_m,nav.p.margin_m)
                nav.previous,_ = nav.mppi(pose,twist,boxes)
            totals = {}
            for (section,op),count in ledger.items():
                totals.setdefault(section,{})[op] = int(count)
            # NumPy's allocator participates in tracemalloc. Include Python heap and
            # all simultaneously live temporaries during one native replan + MPPI tick.
            plain = classical.ClassicalNavigator(course,"mppi",**opts)
            tracemalloc.start()
            plain.route = classical.observed_route(pose[:2],course.goal[:2],boxes,course.limits,plain.p.route_resolution_m,plain.p.margin_m)
            plain.mppi(pose,twist,boxes)
            _,peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            samples.append(dict(case=name,n=len(active),active_boxes=active,expansions=work["astar_expansions"],
                                operations=totals,ops_per_decision=sum(ledger.values())/len(active),
                                structure=dict(work),peak_traced_bytes=peak))
        result[k]=dict(cases=samples, mean_ops=float(np.average([r["ops_per_decision"] for r in samples],
                                               weights=[r["n"] for r in samples])),
                       expansions_per_replan=float(np.mean([r["expansions"] for r in samples])),
                       mean_active_boxes=float(np.mean([b for r in samples for b in r["active_boxes"]])),
                       peak_traced_bytes=max(r["peak_traced_bytes"] for r in samples),
                       rollout_output_bytes=k*PARAMETERS["mppi_horizon_steps"]*7*8)
    return result


def archived_workload(cases):
    """Replay only the archived A* calls and count expanded nodes, including unsuccessful searches."""
    import sys
    from channel_competition.classical_navigation import observed_route
    result = {}
    for k in (64,384):
        method = "astar_dynamic_mppi_64" if k == 64 else "astar_dynamic_mppi"
        records = []
        for case in cases:
            folder = PILOT / method / case["spec"]["name"]
            source = next(folder.glob("*_neural.json"))
            stats = json.loads(source.with_name(source.name.replace("_neural.json",".json")).read_text())
            rows = json.loads(source.read_text())
            expanded = []
            def profile(frame,event,arg):
                if event=="return" and frame.f_code is observed_route.__code__:
                    expanded.append(len(frame.f_locals["closed"]))
            last = None
            for row in rows:
                step = round(row["time_s"]/.02)
                if last is None or (step-last)*.02 >= PARAMETERS["route_replan_s"]-1e-8:
                    last = step
                    sys.setprofile(profile)
                    try:
                        observed_route(np.array(row["observed_pose"][:2]),np.array(case["spec"]["goal"][:2]),
                                       np.array(row["boxes"]).reshape(-1,8),case["spec"]["limits"],
                                       PARAMETERS["route_resolution_m"],PARAMETERS["margin_m"])
                    finally:
                        sys.setprofile(None)
            assert len(expanded) == stats["controller_budget"]["route_updates"]
            records.append(dict(case=case["spec"]["name"], ticks=len(rows), replans=len(expanded),
                                expansions=sum(expanded), active_boxes=sum(len(row["boxes"]) for row in rows)))
        ticks = sum(r["ticks"] for r in records)
        replans = sum(r["replans"] for r in records)
        result[k] = dict(ticks=ticks, replans=replans,replan_fraction=replans/ticks,
                         active_boxes_per_tick=sum(r["active_boxes"] for r in records)/ticks,
                         expanded_per_replan=sum(r["expansions"] for r in records)/replans,cases=records)
    return result


def shared_windows(case, preset):
    """Capture raw causal estimator inputs at decision ticks of a local Pilot24 reference replay."""
    from copy import deepcopy
    import pickle
    from unittest.mock import patch
    from channel_competition.bio_navigation import BioNavigator, DEFAULT_CHECKPOINT
    from channel_competition.paper_benchmark import _run_one

    folder = ROOT / "pilot_inputs"
    folder.mkdir(exist_ok=True)
    path = folder / (case["spec"]["name"]+".pkl")
    if path.exists():
        with path.open("rb") as stream:
            return pickle.load(stream)
    ticks = []
    original = BioNavigator.command
    def capture(nav, pose, twist, variance, tracks, step):
        if nav.last_step is None or step-nav.last_step >= nav.update_steps:
            ticks.append((pose.copy(),twist.copy(),variance,deepcopy(tracks),step))
        return original(nav,pose,twist,variance,tracks,step)
    with patch.object(BioNavigator,"command",capture):
        _run_one((folder,case,preset.get("controller_label","flynav_core"),DEFAULT_CHECKPOINT,preset))
    windows = [ticks[start:start+5] for start in (max(0,min(len(ticks)-5,int(len(ticks)*p)-2))
                                                   for p in (1/6,.5,5/6))]
    with path.with_suffix(".pending").open("wb") as stream:
        pickle.dump(windows,stream)
    path.with_suffix(".pending").replace(path)
    return windows


def timings(cases, tuning, resume):
    import importlib.util
    from channel_competition.flynav_core import FlyNavCoreNavigator
    from channel_competition.modern_baselines import ModernNavigator
    from channel_competition.paper_benchmark import resolve_controller
    from channel_competition.paper_statistics import wilcoxon_pair

    legacy_spec = importlib.util.spec_from_file_location("p1_geometry_reference",ROOT/"p1_geometry_reference.py")
    legacy = importlib.util.module_from_spec(legacy_spec)
    legacy_spec.loader.exec_module(legacy)
    folder = ROOT / "pilot_timing"
    folder.mkdir(exist_ok=True)
    preset = resolve_controller("flynav_core_s101",MODELS,folder,True,telemetry=False,backend="openvino")
    methods = ["flynav_core", *(f"{e}_{k}" for e in ("numpy","openvino","torchscript") for k in (64,384)),
               "orca","c3bf_qp","p1_orca","p1_c3bf_qp"]
    course, pose, twist, boxes, route, previous = pilot_state(cases[0])
    warm = ClassicalNavigator(course,"mppi",parameters=PARAMETERS)
    warm.route, warm.previous = route, previous
    for engine in ("openvino","torchscript"):
        for k in (1,64,384):
            controls = np.zeros((k,warm.p.mppi_horizon_steps,2))
            kernel(engine,k)(pack(warm,controls,pose,twist,boxes))
    samples = {m:{} for m in methods}
    for i,case in enumerate(cases):
        name = case["spec"]["name"]
        output = folder / (name + ".json")
        if resume and output.exists():
            measured = json.loads(output.read_text())
        else:
            measured = {}
            windows = shared_windows(case,preset)
            course = SimpleNamespace(goal=np.asarray(case["spec"]["goal"]),limits=case["spec"]["limits"])
            for method in methods[i%len(methods):]+methods[:i%len(methods)]:
                ticks = []
                for window in windows:
                    if method == "flynav_core":
                        nav = FlyNavCoreNavigator(course,preset["controller_checkpoint"],case["intent_seed"],
                                                  runtime=preset["controller_runtime"],backend="openvino")
                    elif method.startswith("p1_"):
                        nav = legacy.ModernNavigator(course,method[3:])
                    elif method in tuning:
                        nav = ModernNavigator(course,method,tuning[method])
                    else:
                        engine,k = method.split("_")
                        opts = dict(parameters=PARAMETERS|dict(mppi_samples=int(k)),seed=case["seed"])
                        nav = (ClassicalNavigator(course,"mppi",**opts) if engine=="numpy" else
                               CompiledMPPI(course,"mppi",engine=engine,**opts))
                    nav.trace_activity = ()
                    for args in window:
                        nav.command(*args)
                        ticks.append(nav.trace[-1]["decision_ms"])
                measured[method] = ticks
            save_json(output.with_suffix(".pending"),measured)
            output.with_suffix(".pending").replace(output)
        for method in methods:
            samples[method][name] = measured[method]
    results = {}
    def compare_means(left,right):
        names = list(left)
        diff = {n:np.mean(left[n])-np.mean(right[n]) for n in names}
        mirrors = sorted({n.rsplit("_",1)[0] for n in names})
        return dict(cases=wilcoxon_pair(list(diff.values()),np.zeros(len(names))),
                    mirrors=wilcoxon_pair([(diff[m+"_L"]+diff[m+"_R"])/2 for m in mirrors],np.zeros(len(mirrors))))
    for method,data in samples.items():
        values = np.concatenate(list(data.values()))
        results[method] = dict(n=len(values),mean_ms=float(values.mean()),p95_ms=float(np.quantile(values,.95)),
                               over_100_ms_rate=float(np.mean(values>100)),case_means={k:float(np.mean(v)) for k,v in data.items()})
        if method!="flynav_core":
            results[method]["paired_vs_core"] = compare_means(data,samples["flynav_core"])
        if method.startswith(("openvino_","torchscript_")):
            results[method]["paired_vs_numpy"] = compare_means(data,samples["numpy_"+method.split("_")[1]])
    return results


def main():
    from channel_competition.paper_latency import pin_performance_core
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,choices=[1],default=1)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--phase",choices=("counts","archive","timing"),required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    affinity=pin_performance_core()
    cases=benchmark_suite()
    path=ROOT/"compute_fairness.json"
    if args.phase=="counts":
        checks = {engine:equivalence(cases,engine) for engine in ("openvino","torchscript")}
        for check in checks.values():
            check["accepted"] = max(check["max_abs"].values()) < 1e-5
        if not checks["torchscript"]["accepted"]:
            save_json(ROOT/"mppi_precision_failure.json",checks)
            raise ValueError(checks["torchscript"]["max_abs"])
        result = dict(equivalence=checks, neural=neural_counts(), classical=classical_counts(cases),
                      classical_eight_slot_count=classical_counts(cases,all_slots=True),
                      count_convention="Matrix MAC=2 FLOPs; extra scalar arithmetic and named elementary functions count once per output element. Comparisons, indexing, min/max/clipping, RNG and heap operations excluded. Softmax comprises sub, exp, reduction, division. Named composite activations count once. MPPI counts are broadcast expression counts on five consecutive archived mid-episode observations per scene, with one replan. Eight-slot analytical counterfactual fills missing slots with duplicate boxes (distant boxes when empty), preserving geometry. Reported peak is traced NumPy + Python allocation during one replan decision; native library scratch and code excluded. Seven rollout result scalars per sample per step.",
                      implementation="NumPy RNG, A*, importance weighting and command update shared; PyTorch static horizon graph evaluates rollout, prediction, SAT, path projection and cost, padded to 8 boxes and 44 nearby segments. Unselected route branch is evaluated in the compiled graph. FP32 OpenVINO CPU and FP64 frozen TorchScript CPU.")
    elif args.phase=="archive":
        result=json.loads(path.read_text())
        result["archived_workload"] = archived_workload(cases)
        for k,work in result["archived_workload"].items():
            for column in ("classical","classical_eight_slot_count"):
                entry=result[column][str(k)]
                sampled=sum(sum(r["operations"]["observed_route"].values()) for r in entry["cases"])
                samples=sum(r["n"] for r in entry["cases"])
                entry["mean_ops_at_archived_replan_frequency"] = (entry["mean_ops"]-sampled/samples+
                    sampled/len(entry["cases"])*work["replan_fraction"])
    else:
        result=json.loads(path.read_text())
        result["timing"]=timings(cases,json.loads((ROOT/"baseline_lock.json").read_text())["selected"],args.resume)
        result.update(affinity=affinity,workers=1,native_threads=1,
                      timing_protocol="Fixed raw causal Pilot24 input replay. Three five-decision windows centered at 1/6, 1/2 and 5/6 of each reference episode. Cold controller state at each window, one replan per five ticks. Rotate methods per scene. Timer includes causal encoding, planning and inference. All models and kernels compiled before timing. The selected one-trajectory compiled graph also returns a cost; NumPy only needs its gaps. Statistical units are 24 case means and 12 mirror means.")
    save_json(path,result)


if __name__ == "__main__":
    main()
