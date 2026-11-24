"""Synthetic curriculum worlds and independently seeded validation layouts."""

from copy import deepcopy

import numpy as np

from common.go2.geometry import FOOTPRINT, footprint_boundary_clearance, rectangle_clearances


FAMILIES = ("static_clutter", "competing_walls", "dynamic_crossing", "returning_and_rear", "dense_mixed")
TRAIN_LAYOUT_BASE = 1_000_000
VALIDATION_LAYOUT_SEED = 2_000_019
HELDOUT_LAYOUT_SEED = 3_000_071


def wall(name, x, y, hx, hy, yaw=0.0):
    return dict(name=name, center=[float(x), float(y)], half_size=[float(hx), float(hy)], yaw=float(yaw))


def actor(name, x, y, hx, hy, times, offsets, repeat=False):
    return dict(
        wall(name, x, y, hx, hy),
        motion=dict(times=list(map(float, times)), offsets=[[float(dx), float(dy)] for dx, dy in offsets],
                    repeat=repeat),
    )


def mirror(spec, sign, name):
    result = deepcopy(spec)
    result["name"], result["mirror"] = name, sign
    for key in ("start", "goal"):
        result[key][1] *= sign
        result[key][2] *= sign
    low, high = result["limits"][2:]
    if sign < 0:
        result["limits"][2:] = [-high, -low]
    for box in result["objects"]:
        box["center"][1] *= sign
        box["yaw"] *= sign
        if "motion" in box:
            for offset in box["motion"]["offsets"]:
                offset[1] *= sign
    return result


def alternating_walls(rng, count, length, gap, yaw_limit):
    sign = rng.choice((-1, 1))
    walls = []
    for i in range(count):
        x = length * (i + 1) / (count + 1) + rng.uniform(-0.20, 0.20)
        hx = rng.uniform(0.12, 0.25)
        direction = sign * (-1) ** i
        yaw = rng.uniform(-yaw_limit, yaw_limit)
        edge = gap / 2 - 0.75 + rng.uniform(-0.11, 0.11)
        support = rng.uniform(0.62, 0.91)
        hy = (support - hx * abs(np.sin(yaw))) / np.cos(yaw)
        y = direction * (edge + support)
        walls.append(wall(f"wall_{i + 1}", x, y, hx, hy, yaw))
    return walls


def gapped_walls(rng, stations, length, span, gap, yaw_limit):
    sign = rng.choice((-1, 1))
    boxes = []
    for i in range(stations):
        x = length * (i + 1) / (stations + 1) + rng.uniform(-0.24, 0.24)
        center = sign * (-1) ** i * rng.uniform(0.35, 0.71)
        for side in (-1, 1):
            edge, far = center + side * gap / 2, side * (span + 0.18)
            hx, yaw = rng.uniform(0.14, 0.24), rng.uniform(-yaw_limit, yaw_limit)
            hy = (abs(far - edge) / 2 - hx * abs(np.sin(yaw))) / np.cos(yaw)
            boxes.append(wall(f"wall_{len(boxes)+1}", x, (edge + far) / 2, hx, hy, yaw))
    return boxes


def crossing(rng, name, x, speed, *, stalled=False, period_phase=False, side=None):
    direction = rng.choice((-1, 1)) if side is None else side
    start = rng.uniform(1.35, 2.05)
    offset = start + (rng.uniform(-0.10, 0.16) if stalled else rng.uniform(1.55, 2.05))
    delay = rng.uniform(0.10, 1.7)
    cross = offset / speed
    hx, hy = rng.uniform(0.19, 0.30, 2)
    if stalled:
        return actor(name, x, -direction * start, hx, hy, [0, delay, delay + cross],
                     [[0, 0], [0, 0], [0, direction * offset]])
    wait = rng.uniform(0.10, 1.1)
    phase = rng.uniform(0.0, 2.0 * cross) if period_phase else 0.0
    stamps = [0, delay, delay + cross, delay + cross + wait, delay + 2 * cross + wait]
    trajectory = actor(name, x, -direction * start, hx, hy, stamps,
                       [[0, 0], [0, 0], [0, direction * offset], [0, direction * offset], [0, 0]], True)
    if phase > 0:
        schedule = trajectory["motion"]
        times = np.asarray(schedule["times"])
        ys = np.asarray(schedule["offsets"])[:, 1]
        shift = float(np.interp(phase, times, ys))
        knots = sorted(set([0.0, float(times[-1]), *((times[1:] - phase) % times[-1]).tolist()]))
        shifted = np.interp((np.asarray(knots) + phase) % times[-1], times, ys)
        trajectory["center"][1] += shift
        schedule.update(times=knots, offsets=[[0.0, float(y - shift)] for y in shifted])
    return trajectory


def encounter(rng, pattern, x=2.0, rear_speed=(0.8, 1.3)):
    sign = rng.choice((-1, 1))
    hx, hy = rng.uniform(0.19, 0.29, 2)
    if pattern == "rear":
        speed = rng.uniform(*rear_speed)
        duration = rng.uniform(1.8, 3.2)
        delay = rng.uniform(0.24, 0.57)
        return actor("rear", -rng.uniform(1.13, 1.66), sign * rng.uniform(0.12, 0.44), hx, hy,
                     [0, delay, delay + duration], [[0, 0], [0, 0], [speed * duration, sign * rng.uniform(-0.14, 0.03)]])
    if pattern == "cut_in":
        start, delay = rng.uniform(1.5, 1.9), rng.uniform(0.15, 1.4)
        duration = (start + 1.55) / rng.uniform(0.78, 1.18)
        return actor("cut_in", x, -sign * start, hx, hy, [0, delay, delay + duration],
                     [[0, 0], [0, 0], [rng.uniform(-0.15, 0.25), sign * (start + 1.55)]])
    start = rng.uniform(1.20, 1.70)
    turn = start + rng.uniform(0.38, 0.80)
    delay = rng.uniform(0.3, 1.3)
    outbound = turn / rng.uniform(0.53, 0.84)
    inbound = turn / rng.uniform(0.73, 1.05)
    stride = rng.uniform(0.06, 0.34)
    return actor(
        "arc", x, -sign * start, hx, hy,
        [0, delay, delay + 0.72 * outbound, delay + outbound, delay + outbound + 0.62 * inbound,
         delay + outbound + inbound],
        [[0, 0], [0, 0], [0.55 * stride, sign * 0.82 * turn], [stride, sign * turn],
         [-0.37 * stride, sign * 0.32 * turn], [-1.15 * stride, -sign * 0.16]],
    )


def curriculum_case(rng, family, index, *, short_exit=False, egress_training=False):
    length, span = rng.uniform(6.7, 9.3), rng.uniform(2.3, 3.0)
    start = [0.0, float(rng.uniform(-0.13, 0.13)), float(rng.uniform(-0.16, 0.16))]
    goal_y = 0.0
    extension = rng.uniform(0.9, 1.7)
    if short_exit and egress_training:
        outer = rng.uniform(2.04, 2.75)
        length = rng.uniform(4.45, 5.82)
        side = rng.choice((-1, 1))
        boxes = [
            wall("wall_1", 0.29 * length, rng.uniform(-0.11, 0.11), 0.15, 0.37, rng.uniform(-0.25, 0.25)),
            wall("wall_2", 0.49 * length, -side * rng.uniform(0.70, 1.08), 0.43, 0.36, rng.uniform(-0.7, 0.7)),
            wall("wall_3", 0.66 * length, side * rng.uniform(0.91, 1.27), 0.52, 0.32, rng.uniform(-0.7, 0.7)),
            wall("wall_4", 0.83 * length, -side * rng.uniform(0.06, 0.60), rng.uniform(0.10, 0.45),
                 rng.uniform(0.18, 0.47), rng.uniform(-0.8, 0.8)),
        ]
        last = boxes[-1]
        pad = np.asarray(last["half_size"]) @ abs(np.array([np.cos(last["yaw"]), np.sin(last["yaw"])]))
        far = last["center"][0] + pad
        runway = rng.uniform(0.79, 1.22)
        limits = [-1.95, float(far + runway), -outer, outer]
        goal = [float(far + min(0.69, runway - 0.19)), float(rng.uniform(-0.55, 0.55)), 0.0]
        if index % 3:
            center = np.array([box["center"] for box in boxes])
            half = np.array([box["half_size"] for box in boxes])
            yaw = np.array([box["yaw"] for box in boxes])
            for _ in range(16):
                candidate = np.array([rng.uniform(0.56 * length, far + 0.14),
                                      rng.uniform(-0.59, 0.59), rng.uniform(-1.25, 1.25)])
                gap = rectangle_clearances(candidate, FOOTPRINT, center, half, yaw).min()
                if gap > 0.035 and footprint_boundary_clearance(candidate, limits) > 0.07:
                    start = candidate.tolist()
                    break
        return dict(name=f"egress_{index}", family=family, pattern="short_exit", start=start,
                    goal=goal, length=goal[0], limits=limits, occlusion=True, objects=boxes)
    if short_exit:
        # Randomized offset four-wall layout with a short exit and little turn room.
        length, span = rng.uniform(3.45, 5.25), rng.uniform(1.64, 2.58)
        extension = rng.uniform(0.0, 0.44)
        start[1] = float(rng.uniform(-0.46, 0.46))
        start[2] = float(rng.uniform(-0.38, 0.38))
        side = rng.choice((-1, 1))
        boxes = [wall("wall_1", 0.28 * length, -side * rng.uniform(0.56, 0.86), 0.18, 0.43),
                 wall("wall_2", 0.48 * length, side * rng.uniform(0.52, 0.82), 0.20, 0.48),
                 wall("wall_3", 0.70 * length, -side * rng.uniform(0.39, 0.65), 0.19, 0.42),
                 wall("wall_4", length - rng.uniform(0.78, 1.08), side * (span - 0.43), 0.22, 0.45)]
        goal_y = float(rng.uniform(-0.65, 0.65))
        pattern = "short_exit"
    elif family == "static_clutter":
        count = 4 if index % 4 else 2
        if index % 3 == 0:
            boxes = gapped_walls(rng, 2, length, span, rng.uniform(0.96, 1.48), 0.13)
            pattern = "narrow_gaps"
        else:
            boxes = alternating_walls(rng, count, length, rng.uniform(0.93, 1.55), 0.20)
            pattern = "staggered"
    elif family == "competing_walls":
        boxes = [wall("wall_1", rng.uniform(2.0, 3.1), rng.uniform(-0.15, 0.15), 0.19, rng.uniform(0.73, 1.05)),
                 wall("wall_2", rng.uniform(4.0, 5.8), rng.choice((-1, 1)) * rng.uniform(0.42, 0.95), 0.20, 0.79)]
        pattern = "symmetric_wall"
    elif family == "dynamic_crossing":
        stalled = index % 7 < 2
        boxes = [crossing(rng, "crossing", rng.uniform(1.6, 2.9), rng.uniform(0.3, 0.8), stalled=stalled),
                 wall("wall_1", 0.61 * length, rng.choice((-1, 1)) * 0.63, 0.19, 0.66)]
        pattern = "stalled" if stalled else "cross"
    elif family == "returning_and_rear":
        pattern = ("arc", "rear", "cut_in")[index % 3]
        boxes = [encounter(rng, pattern, rng.uniform(1.50, 2.58)),
                 wall("wall_1", 0.54 * length, rng.choice((-1, 1)) * 0.60, 0.19, 0.67),
                 wall("wall_2", 0.76 * length, rng.choice((-1, 1)) * 0.60, 0.17, 0.61)]
    else:
        n, m = rng.integers(4, 6), rng.integers(2, 5)
        boxes = alternating_walls(rng, n, length, rng.uniform(1.36, 1.77), 0.18)
        for j in range(m):
            x = length * (j + 0.9) / (m + 1) + rng.uniform(-0.35, 0.35)
            moving = encounter(rng, "arc", x) if j == m - 1 and index % 2 else crossing(
                rng, f"crossing_{j + 1}", x, rng.uniform(0.33, 0.73), period_phase=True
            )
            boxes.append(moving)
        pattern = "mixed"
    return dict(
        name=f"{family}_{index}", family=family, pattern=pattern, start=start, goal=[length, goal_y, 0.0],
        length=length, limits=[-1.95, length + extension, -span, span], occlusion=True, objects=boxes,
    )


def curriculum_batch(seed, stage, round_index, count):
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_LAYOUT_BASE, seed, stage, round_index]))
    # Rehearse earlier families as later traffic is introduced.
    focus = (FAMILIES[:2], FAMILIES[2:3], FAMILIES[3:4], FAMILIES[4:])[stage - 1]
    choices = FAMILIES[:stage + 1]
    result = []
    for i in range(count):
        family = rng.choice(choices if i % 4 == 0 else focus)
        short = family == "static_clutter" and i % 3 != 0
        result.append(curriculum_case(rng, family, i + count * round_index, short_exit=short, egress_training=True))
    return result, rng


def validation_suite(pairs_per_family=4):
    rng = np.random.default_rng(VALIDATION_LAYOUT_SEED)
    cases = []
    for family in FAMILIES:
        for i in range(pairs_per_family):
            base = curriculum_case(rng, family, i, short_exit=family == "static_clutter" and i % 2 == 0)
            for sign, side in ((1, "L"), (-1, "R")):
                cases.append(mirror(base, sign, f"val_{family}_{i + 1:02d}_{side}"))
    return cases, rng


def egress_batch(seed, round_index, count):
    """Field-actuator adaptation concentrates on independently sampled short exits."""
    rng = np.random.default_rng(np.random.SeedSequence([3_950_000, seed, round_index]))
    cases = []
    for i in range(count):
        spec = curriculum_case(rng, "static_clutter", i, short_exit=True, egress_training=True)
        if i % 2 and spec["start"][0] > 0.0:
            spec["initial_velocity"] = [float(rng.uniform(-0.19, 0.27)),
                                        float(rng.uniform(-0.50, 0.50)), 0.0]
        spec["region_task"] = True
        cases.append(spec)
    return cases, rng


def heldout_suite():
    """Ten independent layouts per family, each evaluated with its reflection."""
    cases = []
    for family_index, family in enumerate(FAMILIES):
        for index in range(10):
            rng = np.random.default_rng(np.random.SeedSequence([HELDOUT_LAYOUT_SEED, family_index, index]))
            length = rng.uniform(8.7, 10.3)
            span = rng.uniform(2.50, 3.15)
            deadline = 42.0
            if family == "static_clutter":
                length = rng.uniform(9.8, 11.9)
                boxes = gapped_walls(rng, 2 + index % 2, length, span, rng.uniform(0.95, 1.35), 0.21)
                pattern, deadline = "shifted_apertures", 54.0
            elif family == "competing_walls":
                boxes = [
                    wall("wall_1", rng.uniform(2.35, 3.18), rng.uniform(-0.12, 0.12),
                         rng.uniform(0.14, 0.24), rng.uniform(0.75, 1.0)),
                    wall("wall_2", rng.uniform(4.3, 5.6), rng.choice((-1, 1)) * rng.uniform(0.47, 0.89),
                         rng.uniform(0.14, 0.22), rng.uniform(0.72, 0.91), rng.uniform(-0.16, 0.16)),
                ]
                pattern = "symmetric_wall"
            elif family == "dynamic_crossing":
                stalled = index >= 6
                boxes = [
                    crossing(rng, "crossing_1", rng.uniform(1.60, 2.84), rng.uniform(0.35, 0.75), stalled=stalled),
                    wall("wall_1", rng.uniform(3.9, 5.2), rng.choice((-1, 1)) * 0.75, 0.19, 0.78),
                ]
                if not stalled:
                    boxes.append(crossing(rng, "crossing_2", rng.uniform(5.85, 7.4), rng.uniform(0.35, 0.75),
                                          period_phase=True))
                pattern = "stalled_after_crossing" if stalled else "continuous_crossing"
            elif family == "returning_and_rear":
                pattern = ("arc",) * 4 + ("cut_in",) * 3 + ("rear",) * 3
                pattern = pattern[index]
                boxes = [
                    encounter(rng, pattern, rng.uniform(1.62, 2.56), rear_speed=(0.9, 1.3)),
                    wall("wall_1", rng.uniform(4.12, 5.1), rng.choice((-1, 1)) * rng.uniform(0.42, 0.81),
                         0.17, 0.72),
                    wall("wall_2", rng.uniform(6.1, 7.4), rng.choice((-1, 1)) * rng.uniform(0.42, 0.81),
                         0.16, 0.65),
                ]
            else:
                length, deadline = rng.uniform(12.1, 15.5), 68.0
                static_count, moving_count = 4 + index % 2, 3 + (index // 2) % 2
                boxes = alternating_walls(rng, static_count, length, rng.uniform(1.15, 1.58), 0.23)
                for i in range(moving_count):
                    x = length * (i + 1) / (moving_count + 1) + rng.uniform(-0.3, 0.3)
                    if i == moving_count - 1:
                        mover = encounter(rng, "arc", x)
                    else:
                        mover = crossing(rng, f"crossing_{i+1}", x, rng.uniform(0.35, 0.75), period_phase=True)
                    boxes.append(mover)
                pattern = "interleaved"
            start = [0.0, float(rng.uniform(-0.045, 0.045)), float(rng.uniform(-0.10, 0.10))]
            spec = dict(family=family, pattern=pattern, start=start, goal=[length, 0.0, 0.0], length=length,
                        limits=[-2.1, length + 1.5, -span, span], occlusion=True, objects=boxes)
            pair = f"{family}_{index + 1:02d}"
            case_seed = 3_100_000 + 100 * family_index + index
            for sign, side in ((1, "L"), (-1, "R")):
                cases.append(dict(
                    family=family, pair=pair, seed=case_seed, intent_seed=case_seed + 100_000,
                    deadline_s=deadline, spec=mirror(spec, sign, f"{pair}_{side}"),
                ))
    return cases
