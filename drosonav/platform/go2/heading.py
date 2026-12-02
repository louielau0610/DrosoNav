"""Causal heading, gyro bias and landmark geometry estimation for neural navigation.

This ordinary sensory filter is not the biological navigation network. It uses
only delayed relative-angle/position observations; no absolute simulation
heading. With geometry=False and mapping_walk=0, a nonrotating object's measured
egocentric axis is a translation-invariant angular reference. Its unknown world
angle is initialized from the uncertain heading prior, never supplied by the
environment. This explicit mode does not assume that a point bearing is such
an axis and must not be used for rotating objects without further modelling.
"""

from dataclasses import dataclass, asdict
import numpy as np
from drosonav.platform.go2.localization import DT, wrap
from drosonav.platform.go2.landmark_sensing import BearingHistory


class AnchorAssociation:
    """Scalar circular anchor retained by the causal heading filter."""

    def __init__(self, offset):
        self.offset = float(offset)
        self.updates, self.uses = 1, 0

    def angle(self):
        return self.offset

    def shift_reference(self, shift):
        self.offset = float(wrap(self.offset + shift))

    def associate(self, target, gain):
        self.offset = float(wrap(self.offset + gain * wrap(target - self.offset)))
        self.updates += 1


@dataclass
class HeadingParameters:
    bearing_std: float = 0.015
    position_std: float = 0.004
    gyro_std: float = 0.008
    heading_walk: float = 2e-5
    bias_walk: float = 1e-7
    mapping_walk: float = 1e-7
    inverse_depth_std: float = 0.03
    initial_heading_std: float = 0.01
    expression_gate: float = 0.12
    confirmation_seconds: float = 0.4
    maximum_contexts: int = 2
    geometry: bool = True
    estimate_bias: bool = True
    selective: bool = True
    learn: bool = True
    readout: bool = True


class HeadingEstimator:
    """Inverse-depth joint filter with gated, limited context memories.

    Contexts initialize from causal predicted heading and its cross-covariance;
    their first samples are not extra absolute-heading anchors. Innovations
    and learning targets precede the current correction. Reference shifts
    transport inactive maps too. Covariance is a local Gaussian approximation;
    correlated cue changes and ambiguous geometry need not be identifiable.
    """

    def __init__(self, parameters=None, initial_heading=0.0):
        self.p = parameters or HeadingParameters()
        self.x = np.array([initial_heading, 0.0])
        self.covariance = np.diag(
            [self.p.initial_heading_std**2, 0.02**2 if self.p.estimate_bias else 0.0]
        )
        self.history = BearingHistory()
        self.positions, self.memories, self.pending, self.last_active = {}, {}, {}, {}
        self.heading = float(initial_heading)
        self.last_fresh_step = None
        self.creations = self.retrievals = self.rejections = 0
        self.last = {}

    @property
    def indices(self):
        return {key: value[0]["index"] for key, value in self.memories.items()}

    def _add(self, identity, phase, position, age):
        index = len(self.x)
        association = AnchorAssociation(wrap(self.x[0] - phase))
        entry = dict(
            index=index, origin=position.copy(), association=association, memory_id=self.creations
        )
        h = np.zeros(index)
        h[0] = 1.0
        h[1] = age
        old = self.covariance
        cross = old @ h
        self.covariance = np.zeros((index + 2, index + 2))
        self.covariance[:index, :index] = old
        self.covariance[:index, index] = cross
        self.covariance[index, :index] = cross
        self.covariance[index, index] = h @ cross + self.p.bearing_std**2
        self.covariance[index + 1, index + 1] = self.p.inverse_depth_std**2 if self.p.geometry else 0.0
        self.x = np.r_[self.x, association.angle(), 0.0]
        bank = self.memories.setdefault(identity, [])
        if len(bank) == self.p.maximum_contexts:
            victim = min(bank, key=lambda e: e["association"].uses)
            bank.remove(victim)
            removed = [victim["index"], victim["index"] + 1]
            self.x = np.delete(self.x, removed)
            self.covariance = np.delete(np.delete(self.covariance, removed, axis=0), removed, axis=1)
            for other_bank in self.memories.values():
                for other in other_bank:
                    if other["index"] > removed[0]:
                        other["index"] -= 2
            entry["index"] -= 2
        bank.append(entry)
        self.creations += 1
        return entry

    def _measurement(self, entry, phase, position, age):
        index = entry["index"]
        angle, rho = entry["association"].angle(), self.x[index + 1]
        displacement = position - entry["origin"]
        unit = np.array([np.cos(angle), np.sin(angle)])
        ray = unit - rho * displacement
        norm2 = float(ray @ ray)
        # The local chart is invalid at its landmark: withhold this observation.
        if norm2 < 0.01:
            return None
        azimuth = np.arctan2(ray[1], ray[0])
        da = (1.0 - rho * (displacement @ unit)) / norm2
        dr = (displacement[0] * unit[1] - displacement[1] * unit[0]) / norm2
        h = np.zeros(len(self.x))
        h[0], h[1], h[index] = 1.0, age if self.p.estimate_bias else 0.0, -da
        h[index + 1] = -dr if self.p.geometry else 0.0
        error = float(wrap(phase - (self.x[0] - azimuth)))
        noise = self.p.bearing_std**2 + self.p.position_std**2 * rho**2 / norm2
        variance = float(h @ self.covariance @ h + noise)
        return dict(entry=entry, error=error, h=h, noise=noise, variance=variance, da=da)

    def _select(self, identity, phase, position, age, elapsed):
        candidates = [self._measurement(e, phase, position, age) for e in self.memories[identity]]
        candidates = [c for c in candidates if c is not None]
        if not candidates:
            return None
        selected = min(candidates, key=lambda c: c["error"] ** 2 / c["variance"] + np.log(c["variance"]))
        gate = self.p.expression_gate + 3 * np.sqrt(selected["variance"])
        if not self.p.selective or abs(selected["error"]) <= gate:
            return self._accept(identity, selected)
        self._quarantine(identity, phase, position, age, elapsed)
        return None

    def _accept(self, identity, selected):
        self.pending.pop(identity, None)
        entry = selected["entry"]
        if self.last_active.get(identity) is not entry:
            if entry["association"].uses:
                self.retrievals += 1
            self.last_active[identity] = entry
        entry["association"].uses += 1
        entry["last_used_step"] = self.history.step
        return selected

    def _quarantine(self, identity, phase, position, age, elapsed):
        self.rejections += 1
        target = float(wrap(self.x[0] - phase))
        old_target, duration = self.pending.get(identity, (target, 0.0))
        if abs(wrap(target - old_target)) > self.p.expression_gate / 2:
            duration = 0.0
        duration += elapsed
        self.pending[identity] = (target, duration)
        if (
            duration >= self.p.confirmation_seconds
            and self.covariance[0, 0] < (self.p.expression_gate / 2) ** 2
        ):
            self._add(identity, phase, position, age)
            self.pending.pop(identity)

    def _choose(self, phases, position, age, elapsed, new):
        chosen = []
        for identity, phase in phases.items():
            if identity not in new:
                item = self._select(identity, phase, position, age, elapsed)
                if item is not None:
                    chosen.append((item["entry"], phase))
        return chosen

    def update(self, gyro, packets, step, position=None, velocity=None):
        phases, fresh, age, dt, angular_velocity = self.history.update(gyro, packets, step, self.x[1])
        self.x[0] = wrap(self.x[0] + dt * angular_velocity)
        n = len(self.x)
        f = np.eye(n)
        f[0, 1] = -dt if self.p.estimate_bias else 0.0
        q = np.zeros(n)
        q[:2] = self.p.heading_walk, self.p.bias_walk if self.p.estimate_bias else 0.0
        q[2::2] = self.p.mapping_walk
        self.covariance = f @ self.covariance @ f.T + np.diag(q * dt)
        if position is not None:
            self.positions[step] = np.asarray(position).copy()
        self.positions.pop(step - 20, None)
        accepted = []
        if fresh and position is not None:
            stamp = self.history.frame["step"]
            acquired = self.positions.get(stamp)
            if acquired is None:
                acquired = np.asarray(position) - age * np.asarray(
                    velocity if velocity is not None else [0.0, 0.0]
                )
            elapsed = (step - self.last_fresh_step) * DT if self.last_fresh_step is not None else DT * 2
            self.last_fresh_step = step
            new = set()
            for identity, phase in phases.items():
                if identity not in self.memories:
                    self._add(identity, phase, acquired, age)
                    new.add(identity)
            chosen = self._choose(phases, acquired, age, elapsed, new)
            # Selection can augment/evict states. Rebuild H after all decisions.
            for entry, phase in chosen:
                accepted.append(self._measurement(entry, phase, acquired, age))
            if accepted:
                self._correct(accepted, age)
        self.heading = float(self.x[0])
        self.last = dict(
            accepted=len(accepted),
            created=self.creations,
            retrieved=self.retrievals,
            rejected=self.rejections,
        )
        return dict(
            heading=self.heading,
            bias=float(self.x[1]),
            yaw_rate=float(gyro - self.x[1]),
            concentration=None,
            visible=len(phases),
            activity=np.empty(0),
            **self.last,
        )

    def _correct(self, measurements, age):
        h = np.asarray([m["h"] for m in measurements])
        error = np.array([m["error"] for m in measurements])
        noise = np.diag([m["noise"] for m in measurements])
        noise += self.p.gyro_std**2 * DT * age
        prior = self.covariance
        gain = np.linalg.solve(h @ prior @ h.T + noise, h @ prior).T
        if not self.p.readout:
            gain[0] = 0.0
        if not self.p.learn:
            for column, item in enumerate(measurements):
                gain[item["entry"]["index"], column] = 0.0
        correction = gain @ error
        self.x += correction
        self.x[0] = wrap(self.x[0])
        active = {m["entry"]["index"]: (column, m) for column, m in enumerate(measurements)}
        for bank in self.memories.values():
            for entry in bank:
                index, association = entry["index"], entry["association"]
                if index in active and self.p.learn:
                    column, measurement = active[index]
                    own = gain[index, column] * error[column]
                    rate = -gain[index, column] * measurement["da"]
                    if 0.0 < rate <= 1.0:
                        # Other innovations recalibrate the reference first.
                        # Own coactivity target uses the PRIOR innovation.
                        association.shift_reference(correction[index] - own)
                        before = association.angle()
                        association.associate(wrap(before + own / rate), rate)
                        actual = float(wrap(association.angle() - before))
                        if abs(error[column]) > 1e-10:
                            gain[index, column] = actual / error[column]
                    else:
                        association.shift_reference(correction[index])
                else:
                    association.shift_reference(correction[index])
                self.x[index] = association.angle()
        # The Joseph update uses the actual angular plastic-readout gain.
        a = np.eye(len(self.x)) - gain @ h
        self.covariance = a @ prior @ a.T + gain @ noise @ gain.T

    def correct_heading(self, heading, variance, transport_age=0.0):
        """Joint correction from a declared external/model heading constraint.

        Inactive associations move with their correlated reference too; this
        does not count as new sensory association learning.
        """
        h = np.zeros(len(self.x))
        h[0] = 1.0
        h[1] = transport_age
        prior = self.covariance
        gain = prior @ h / (h @ prior @ h + variance)
        correction = gain * wrap(heading - self.x[0])
        self.x += correction
        self.x[0] = wrap(self.x[0])
        for bank in self.memories.values():
            for entry in bank:
                index = entry["index"]
                entry["association"].shift_reference(correction[index])
                self.x[index] = entry["association"].angle()
        a = np.eye(len(self.x)) - np.outer(gain, h)
        self.covariance = a @ prior @ a.T + variance * np.outer(gain, gain)
        self.heading = float(self.x[0])

    def snapshot(self):
        values = dict(state=self.x.copy(), covariance=self.covariance.copy())
        for identity, bank in self.memories.items():
            for number, entry in enumerate(bank):
                association = entry["association"]
                values[f"map_{identity}_{number}"] = np.array([association.offset])
                values[f"origin_{identity}_{number}"] = entry["origin"].copy()
        return values

    def budget(self):
        entries = [entry for bank in self.memories.values() for entry in bank]
        arrays = [self.x, self.covariance] + [entry["origin"] for entry in entries]
        return dict(
            backend="ordinary",
            active_means=len(self.x),
            covariance_scalars=self.covariance.size,
            learned_mapping_scalars=len(entries),
            memory_banks=len(entries),
            allocated_numeric_array_bytes=sum(a.nbytes for a in arrays),
            parameters=asdict(self.p),
            scope="Causal heading perception only; no navigation command authority. Python overhead excluded.",
        )
