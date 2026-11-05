"""E3 transient faults around unchanged Go2 low-level control and E2 rollout timing."""
import copy
import numpy as np
from .control import Go2Plant
from .e2_world import Q_STAND, e2_rollout


def fault_strength(fault, time):
    """0=nominal, 1=full scheduled fault; linear ramps optionally soften transitions."""
    if not fault["onset"] <= time < fault["end"]:
        return 0.0
    ramp = fault.get("ramp_seconds", 0.0)
    if ramp == 0:
        return 1.0
    return float(min(1.0, (time - fault["onset"]) / ramp,
                     (fault["end"] - time) / ramp))


class TransientFaultPlant(Go2Plant):
    """Faults belong to the environment, not policy inputs; single leg per case."""
    def __init__(self, faults):
        super().__init__()
        self.faults = faults
        self.execution_log = []

    def reset(self, phase0=0.0):
        super().reset(phase0)
        self.execution_log = []

    def low_level(self, activity, time, standing=False):
        if standing:
            return super().low_level(activity, time, standing=True)
        executed = activity.copy()
        active = [(f, fault_strength(f, time)) for f in self.faults]
        self.model.geom_friction[self.geoms, 0] = self.c.friction
        for fault, strength in active:
            leg = fault["leg"]
            efficacy = 1.0 - strength * (1.0 - fault["severity"])
            if fault["mode"] == "prop_loss":
                executed[leg, 0] = 1.0 - efficacy * (1.0 - executed[leg, 0])
                executed[leg, 1] *= efficacy
            elif fault["mode"] == "brake_loss":
                executed[leg, 0] *= efficacy
            elif fault["mode"] == "foot_slip":
                self.model.geom_friction[self.geoms[leg], 0] = (
                    self.c.friction + strength * (fault["severity"] - self.c.friction))
        tau, feet, stance = super().low_level(executed, time)
        for fault, strength in active:
            if fault["mode"] == "joint_hold" and strength > 0:
                leg = fault["leg"]
                joint = self.vadr[leg, 1]
                hold = (self.c.kp * (Q_STAND[leg, 1] - self.data.qpos[self.qadr[leg, 1]])
                        - self.c.kd * self.data.qvel[joint] + self.data.qfrc_bias[joint])
                blend = strength * (1.0 - fault["severity"])
                index = self.act[leg, 1]
                tau[index] = (1.0 - blend) * tau[index] + blend * hold
                tau = np.clip(tau, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
        self.execution_log.append(dict(time=time, executed_activity=executed.copy(),
                                       actual_filtered=self.filtered_activity.copy()))
        return tau, feet, stance


def e3_worlds(seed, base_count=8, ramp_seconds=0.0, balanced=False):
    """Matched nominal/fault cases. Task, onset, leg and severity are independently sampled.

    Train/dev/confirmation seed ownership is specified in the protocol; this
    generator itself does not read any past confirmation worlds.
    """
    rng = np.random.default_rng(seed)
    worlds = []
    leg_order = rng.permutation(4)
    for j in range(base_count):
        sign = rng.choice([-1, 1])
        first = float(rng.uniform(1.20, 1.45))
        events = [dict(time=first, heading=float(sign * rng.uniform(0.42, 0.56)))]
        family = "turn_start" if j % 2 == 0 else "reversal"
        if balanced:
            # Full 16-base blocks cross four legs, both tasks and both directions.
            family = "turn_start" if (j // 4) % 2 == 0 else "reversal"
            sign = (-1, 1)[(j + j // 4 + j // 8) % 2]
            events[0]["heading"] = abs(events[0]["heading"]) * sign
        if family == "reversal":
            events.append(dict(time=float(rng.uniform(3.1, 3.7)), heading=-0.45 * int(sign)))
        onset, end = float(rng.uniform(2.1, 2.5)), float(rng.uniform(4.35, 4.65))
        leg = int(leg_order[j % 4])
        severity = float(rng.choice([0.10, 0.40]))
        base_id = f"e3_{seed}_{j:03d}"
        base = dict(base_id=base_id, family=family, phase0=float(rng.uniform(0, 1)),
                    initial_speed=float(rng.uniform(0.12, 0.20)), events=events,
                    settings=dict(motor_tau=0.008, friction=0.8), changes=[],
                    window=dict(onset=onset, end=end, leg=leg))
        for mode in ("nominal", "prop_loss", "brake_loss", "joint_hold"):
            case = copy.deepcopy(base)
            fault = dict(mode=mode, leg=leg, onset=onset, end=end,
                         severity=0.15 if mode == "joint_hold" else severity,
                         ramp_seconds=ramp_seconds)
            case.update(id=f"{base_id}_{mode}", condition=mode,
                        faults=[] if mode == "nominal" else [fault])
            worlds.append(case)
    return worlds


def e3_rollout(actor, case):
    """Reuse E2 integration; its legacy fault path sees nominal, with no label passed to actor."""
    from .e3_metrics import transient_metrics
    plant = TransientFaultPlant(case["faults"])
    rollout_case = copy.deepcopy(case)
    rollout_case["fault"] = dict(mode="nominal", leg=0, onset=0.0, end=6.4)
    metric, trace = e2_rollout(actor, rollout_case, plant=plant, collect=False)
    trace["sample_time"] = trace["time"] + 0.02
    # Estimator rows are at decision time; body/error rows are at sample_time.
    for field in ("eta_s", "eta_p", "recovery_gate", "excitation", "nominal_bias", "corrected_residual",
                  "confidence", "evidence_recovery_gate", "prior_relaxation_gate"):
        values = np.asarray([r[field] for r in actor.records])
        trace[field] = np.concatenate([values, np.repeat(values[-1:], len(trace["time"]) - len(values), axis=0)])
    for field in ("executed_activity", "actual_filtered"):
        values = np.asarray([r[field] for r in plant.execution_log])[1::2]
        trace[field] = np.concatenate([values, np.repeat(values[-1:], len(trace["time"]) - len(values), axis=0)])
    # E2 eta-ID metrics target a fixed pre-turn fault and are not applicable here.
    keep = ("response_cost", "directed_yaw_05", "directed_yaw_15", "response_delay",
            "fall", "mechanical_work", "activity_change", "wall_seconds", "physical_steps")
    metric = {k: metric[k] for k in keep if k in metric}
    metric.update(transient_metrics(trace, case))
    return metric, trace
