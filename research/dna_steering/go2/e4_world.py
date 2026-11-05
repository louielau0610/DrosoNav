"""E4 worlds and exact branch state; public Go2 dynamics remain unchanged."""
import copy
import mujoco
import numpy as np
from .e3_world import TransientFaultPlant


def e4_worlds(seed, count=16):
    """Balanced legs/directions/task roles, independent randomized phase and timings."""
    rng = np.random.default_rng(seed)
    worlds = []
    for j in range(count):
        sign = (-1, 1)[(j // 4) % 2]
        reversal = (j // 8) % 2 == 1
        first = float(rng.uniform(1.20, 1.45))
        switch = float(rng.uniform(3.12, 3.48))
        events = [dict(time=first, heading=sign * float(rng.uniform(.45, .55)))]
        if reversal:
            events.append(dict(time=switch, heading=-sign * .45))
        worlds.append(dict(id=f"e4_{seed}_{j:03d}", base_id=j,
            leg=j % 4, sign=sign, family="reversal" if reversal else "turn_start",
            mode=("prop_loss", "brake_loss")[(j+j//4) % 2],
            severity=(.25, .50)[(j//2) % 2],
            profile=("ramp", "repeat")[(j//2+j//8) % 2],
            phase0=float(rng.uniform(0, 1)), initial_speed=float(rng.uniform(.14, .20)),
            events=events, switch=switch,
            onset=float(rng.uniform(1.65, 1.95)), release=float(rng.uniform(3.9, 4.4)),
            anchor_times=[round((switch-.22)/.02)*.02, round((switch+.30)/.02)*.02]))
    return worlds


def demand(world, time):
    heading, speed = 0., world["initial_speed"]
    for event in world["events"]:
        if time + 1e-9 >= event["time"]:
            heading = event["heading"]
    return heading, speed


def scheduled_faults(world, damaged=True, static=False):
    """Hidden schedules are environment metadata, never passed to policy inputs."""
    if not damaged:
        return []
    base = dict(mode=world["mode"], leg=world["leg"], severity=world["severity"])
    if static:
        return [dict(base, onset=0., end=20., ramp_seconds=0.)]
    if world["profile"] == "ramp":
        return [dict(base, onset=world["onset"], end=world["release"], ramp_seconds=.65)]
    # A brief healthy interval followed by renewed impairment, independent of turn direction.
    return [dict(base, onset=world["onset"], end=2.65, ramp_seconds=.10),
            dict(base, onset=2.95, end=world["release"], ramp_seconds=.10)]


def capture(plant, actor):
    """Copy all integration/warmstart and low-level memory at a decision boundary."""
    data = mujoco.MjData(plant.model)
    mujoco.mj_copyData(data, plant.model, plant.data)
    return dict(data=data, torque=plant.torque.copy(), qref=plant.last_qref.copy(),
                filtered=plant.filtered_activity.copy(), phase0=plant.phase0,
                actor=copy.deepcopy(actor))


def restore(plant, anchor):
    mujoco.mj_copyData(plant.data, plant.model, anchor["data"])
    plant.torque[:] = anchor["torque"]
    plant.last_qref = anchor["qref"].copy()
    plant.filtered_activity[:] = anchor["filtered"]
    plant.phase0 = anchor["phase0"]
    plant.execution_log = []
    return copy.deepcopy(anchor["actor"])


def settle(plant, actor, phase0):
    plant.reset(phase0)
    neutral = np.tile([1., 0.], (4, 1))
    for _ in range(100):
        torque, _, _ = plant.low_level(neutral, 0., standing=True)
        for _ in range(5):
            plant.step(torque)
    actor.reset(1)


def advance(plant, raw, time):
    """One 20ms policy step, two shared low-level updates and ten physics steps."""
    for half in range(2):
        torque, _, _ = plant.low_level(raw, time + half*.01)
        for _ in range(5):
            plant.step(torque)


def state_record(plant, heading, speed):
    _, angles, velocity, omega = plant.body_state()
    error = float(np.arctan2(np.sin(heading-angles[2]), np.cos(heading-angles[2])))
    fall = bool(plant.data.qpos[2] < .17 or abs(angles[:2]).max() > .9)
    return np.r_[plant.data.qpos[:3], angles, velocity, omega], error, float(velocity[0]-speed), fall
