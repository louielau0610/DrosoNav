"""First-layer candidate ranking with a policy-free geometry identity cache.

The cache matches geometry only. It never reads cost, network preference,
feasibility or the previously selected candidate. Waiting/recovery actions
are not passage identities and remain under the common planner's checks.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import time
import numpy as np
import torch
from common.go2w.navigation import DT
from .models import UNITS, RateMemory, GRUMemory, OrdinaryMemory


@dataclass
class IntentObservation:
    timestamp_s: float
    dt_s: float
    pose: np.ndarray
    heading_variance: float
    measured_twist: np.ndarray
    previous_command: np.ndarray
    global_goal: np.ndarray
    features: np.ndarray
    geometry_distance: np.ndarray
    candidate_identity: np.ndarray
    candidate_checks: np.ndarray
    track_age_s: dict


class GeometryIdentity:
    """Stable corridor identity, with separately updateable exit geometry.

    At most 12 identities in this bounded two-obstacle prototype. No identity
    is silently evicted during occlusion; overflow is explicitly unrepresented.
    A future long-route implementation needs an explicit completed-region
    lifecycle, rather than LRU eviction of a still remembered intention. This
    prototype covers ONE connected, two-obstacle interaction. Along-route exit
    changes update geometry, not identity; a later disconnected interaction
    must get a new region key in a general navigator.
    """
    def __init__(self, goal, start=None):
        self.goal = np.array(goal[:2], dtype=float)
        self.start = np.zeros(2) if start is None else np.array(start, dtype=float)
        self.routes = []

    def descriptors(self, routes):
        direction = self.goal-self.start
        direction /= np.linalg.norm(direction)
        normal = np.array([-direction[1], direction[0]])
        relative = np.asarray(routes)[:, 1:3]-self.start
        along, lateral = relative@direction, relative@normal
        return np.c_[lateral.mean(1)/.6, along[:, 1]/1.4]

    def associate(self, routes, speeds):
        result = np.full(len(routes), -1, dtype=int)
        eligible = (speeds > 0)&(np.linalg.norm(routes[:, -1]-self.goal, axis=1) < .01)
        indices = np.flatnonzero(eligible)
        # Deterministic geometric ordering, never cost ordering.
        descriptors = self.descriptors(routes)
        indices = sorted(indices, key=lambda i: tuple(descriptors[i]))
        for index in indices:
            descriptor = descriptors[index]
            if self.routes:
                # Entry/exit positions move as the robot progresses and tracks
                # update. Match transverse corridors, NOT entire waypoint
                # vectors: otherwise a straight route silently loses its ID.
                distance = abs(self.descriptors(self.routes)[:, 0]-descriptor[0])
                nearest = int(np.argmin(distance))
                if distance[nearest] < .9:
                    result[index] = nearest
                    # Update only longitudinal/endpoint geometry. Keep the
                    # original transverse anchor to prevent matching drift.
                    direction = self.goal-self.start
                    direction /= np.linalg.norm(direction)
                    delta = (routes[index]-self.routes[nearest])@direction
                    self.routes[nearest] += delta[:, None]*direction
                    continue
            if len(self.routes) < UNITS:
                result[index] = len(self.routes)
                self.routes.append(routes[index].copy())
        points = np.zeros((UNITS, 2))
        if self.routes:
            points[:len(self.routes)] = self.descriptors(self.routes)
        distance = np.linalg.norm(points[:, None]-points[None], axis=-1)
        return result, distance

    def transport(self, rotation, translation):
        """Apply the same SE(2) reference correction as the shared world map.

        All activity stays in its identity slot; this is not a memory reset.
        """
        self.start = rotation@self.start+translation
        self.goal = rotation@self.goal+translation
        self.routes = [route@rotation.T+translation for route in self.routes]


class IntentSelector:
    def __init__(self, name, folder, goal, intervention=None):
        self.name, self.folder = name, Path(folder)
        self.association = GeometryIdentity(goal)
        self.goal = np.asarray(goal).copy()
        self.intervention = intervention
        self.intervened = False
        self.intervention_detail = None
        self.previous_command = np.zeros(2)
        self.last_step = None
        self.state = None
        self.records = []
        self.last = {}
        torch.set_num_threads(1)
        if name == "current":
            self.model = None
        elif name in ("ordinary", "legacy", "ordinary_task"):
            source = "ordinary" if name == "ordinary_task" else name
            params = json.loads((self.folder/f"{source}_training.json").read_text(encoding="utf-8"))["selected"]
            self.model = OrdinaryMemory(params, legacy=name == "legacy", task_evidence=name == "ordinary_task")
        else:
            self.model = GRUMemory(geometry_context=name == 'gru_geometry') if name in ('gru', 'gru_geometry') else RateMemory(name)
            source = "split" if name == "task_gate" else name
            self.model.load_state_dict(torch.load(self.folder/f"{source}.pt", weights_only=True, map_location="cpu"))
            self.model.eval()
            self.state = self.model.initial(1)

    def transport(self, rotation, translation):
        self.association.transport(rotation, translation)
        self.goal[:2] = rotation@self.goal[:2]+translation
        angle = np.arctan2(rotation[1, 0], rotation[0, 0])
        self.goal[2] = (self.goal[2]+angle+np.pi)%(2*np.pi)-np.pi

    def choose(self, *, pose, twist, variance, tracks, step, routes, speeds, departure,
               cost, feasible, near, near_nominal, backup_safe, default, margin,
               rejection_details):
        started = time.perf_counter()
        identity, distance = self.association.associate(routes, speeds)
        count = len(self.association.routes)
        candidate_checks = np.where(feasible, 1, np.where(near_nominal < margin, -1, 0))
        features = np.zeros((UNITS, 8), dtype=np.float32)
        features[:, 0] = -1.
        features[:, 3] = 1.
        features[:, 7] = 1.
        ages = {str(k): (step-v["step"])*DT for k, v in tracks.tracks.items()}
        freshness = np.exp(-max(ages.values(), default=0.)/.8)
        reference_quality = np.exp(-np.sqrt(variance)/.15)
        finite = cost[np.isfinite(cost)]
        minimum = float(finite.min()) if len(finite) else 0.
        for slot in range(count):
            indices = np.flatnonzero(identity == slot)
            if not len(indices):
                continue
            # Summarize every current realization of the identity, including
            # speed/departure variants. A cost does not decide memory retention.
            best = indices[np.argmin(cost[indices])]
            status = int(candidate_checks[indices].max())
            utility = float(np.clip(1-(cost[best]-minimum)/3., -1., 1.))
            confidence = freshness*reference_quality
            if status == 0:
                confidence *= .3
            # Deviation is distance to the matched world route, not yaw rate.
            poly = self.association.routes[slot]
            delta = np.diff(poly, axis=0)
            fraction = np.clip(np.sum((pose[:2]-poly[:-1])*delta, axis=1)/
                               np.maximum(np.sum(delta*delta, axis=1), 1e-9), 0, 1)
            deviation = np.linalg.norm(pose[:2]-(poly[:-1]+fraction[:, None]*delta), axis=1).min()
            features[slot] = [utility, confidence, status == -1, status == 0,
                              min(1., deviation), 0.,
                              np.clip(near_nominal[best], -1., 1.), 1-confidence]
        dt = (step-self.last_step)*DT if self.last_step is not None else .1
        self.last_step = step
        observation = IntentObservation(step*DT, dt, pose.copy(), float(variance),
            twist.copy(), self.previous_command.copy(), self.goal.copy(), features,
            distance, identity, candidate_checks, ages)
        valid = np.arange(UNITS) < count
        if self.model is None:
            score = features[None, :, 0].copy()
            internal = {}
        elif isinstance(self.model, OrdinaryMemory):
            score, internal = self.model.step(features[None], dt)
        else:
            with torch.no_grad():
                score, self.state, internal = self.model.step(
                    torch.as_tensor(features[None]), self.state,
                    torch.as_tensor(distance[None], dtype=torch.float32), dt,
                    torch.as_tensor(valid[None], dtype=torch.float32))
                score = score.numpy()
                internal = {k: v.numpy() for k, v in internal.items()}
        score[:, ~valid] = -1e4
        memory = int(np.argmax(score[0])) if count else -1
        # A one-shot causal intervention exchanges TWO VALID activity slots,
        # not output commands, geometry, sensors or feasibility permissions.
        if self.intervention in ("swap", "swap_memory") and not self.intervened and step*DT >= 3.:
            represented = np.unique(identity[(identity >= 0)&feasible])
            if len(represented) >= 2 and isinstance(self.model, RateMemory):
                alternative = int(represented[np.argmin(score[0, represented])])
                chosen = int(represented[np.argmax(score[0, represented])])
                if self.intervention == "swap_memory":
                    chosen = memory
                before = self.state.clone()
                n = UNITS
                for offset in (0, n):
                    temp = self.state[:, :, chosen+offset].clone()
                    self.state[:, :, chosen+offset] = self.state[:, :, alternative+offset]
                    self.state[:, :, alternative+offset] = temp
                self.intervened = True
                # The swapped state is read at the NEXT neural update.
                self.intervention_time = step*DT
                self.intervention_detail = dict(time_s=step*DT, source=chosen, target=alternative,
                    maximum_state_change=float((self.state-before).abs().max()))
        selected = default
        override = "none"
        eligible = feasible&(identity >= 0)
        if self.model is None:
            memory = int(identity[default])
            if not feasible.any():
                override = "all_unavailable_common_recovery"
        elif memory >= 0 and eligible.any():
            # Rank discrete checked candidates; never average two corridors.
            rank = np.full(len(cost), -np.inf)
            rank[eligible] = score[0, identity[eligible]]-.15*np.clip(cost[eligible]-minimum, 0, 10)
            selected = int(np.argmax(rank))
            own = identity == memory
            if not np.any(own&feasible):
                override = "conflict" if own.any() and np.all(candidate_checks[own] == -1) else "unknown"
        elif not feasible.any():
            override = "all_unavailable_common_recovery"
        else:
            override = "unrepresented_common_candidate"
        elapsed = (time.perf_counter()-started)*1000
        self.last = dict(time_s=observation.timestamp_s, dt_s=dt, memory=memory,
                         selected=int(selected), default=int(default), override=override,
                         changed_candidate=bool(selected != default), feasible_count=int(feasible.sum()),
                         identities=identity.tolist(), checks=candidate_checks.tolist(),
                         score=score[0].tolist(), features=features.tolist(),
                         tracks_age_s=ages, latency_ms=elapsed,
                         internal={k: np.asarray(v)[0].tolist() for k, v in internal.items()},
                         intervention_applied=self.intervened,
                         intervention_detail=self.intervention_detail,
                         geometry_distance=distance.tolist(), valid_count=count,
                         local_goal_proposal=routes[selected, 1].tolist(),
                         expression_advice="checked_candidate" if feasible[selected] else "common_recovery",
                         rejections=rejection_details,
                         reasons={"nominal": int((near_nominal < margin).sum()),
                                  "uncertainty": int(((near < margin)&(near_nominal >= margin)).sum()),
                                  "continuation": int((~backup_safe).sum())})
        self.records.append(self.last)
        return selected

    def save(self, path):
        Path(path).write_text(json.dumps(self.records, ensure_ascii=False, allow_nan=False), encoding="utf-8")
