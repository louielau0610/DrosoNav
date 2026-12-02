"""Synthetic curriculum worlds and independently seeded validation layouts."""

from copy import deepcopy

import numpy as np

from drosonav.platform.go2.geometry import FOOTPRINT, footprint_boundary_clearance, rectangle_clearances


FAMILIES = ("static_clutter", "competing_walls", "dynamic_crossing", "returning_and_rear", "dense_mixed")
TRAIN_LAYOUT_BASE = 1_000_000
VALIDATION_LAYOUT_SEED = 2_000_019
HELDOUT_LAYOUT_SEED = 4_000_079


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


def encounter(rng, pattern, x=2.0, rear_speed=(0.8, 1.3), calibrated_launch=False):
    sign = rng.choice((-1, 1))
    hx, hy = rng.uniform(0.19, 0.29, 2)
    if pattern == "rear":
        speed = rng.uniform(*rear_speed)
        duration = rng.uniform(1.45, 1.72) / speed
        delay = rng.uniform(0.55, 0.85)
        x0 = -rng.uniform(0.82, 1.05)
        if calibrated_launch:
            # The pilot mover has a 0.18 m half-length. Set the travel time by
            # the space available to an escaping body after actuator startup.
            hx = 0.18
            x0, delay = rng.uniform(-0.96, -0.78), rng.uniform(0.20, 0.40)
            runway = -x0 - hx - FOOTPRINT[0] + 0.82*(delay-0.20) - 0.035
            duration = min(duration, runway/(speed-0.82))
            end = delay+duration
            return actor("rear", x0, sign*rng.uniform(0.0, 0.14), hx, hy,
                         [0, delay, end, end+0.30], [[0, 0], [0, 0], [speed*duration, sign*0.045],
                                                    [speed*duration+0.12, sign*0.055]])
        return actor("rear", x0, sign * rng.uniform(0.03, 0.18), hx, hy,
                     [0, delay, delay + duration], [[0, 0], [0, 0], [speed * duration, sign * rng.uniform(-0.14, 0.03)]])
    if pattern == "cut_in":
        start = rng.uniform(1.5, 1.9)
        duration = (start + 1.55) / rng.uniform(0.78, 1.18)
        delay = max(0.15, 0.3 + x/0.55 - duration*start/(start + 1.55) + rng.uniform(-0.25, 0.25))
        return actor("cut_in", x, -sign * start, hx, hy, [0, delay, delay + duration],
                     [[0, 0], [0, 0], [rng.uniform(-0.15, 0.25), sign * (start + 1.55)]])
    start = rng.uniform(1.20, 1.70)
    turn = start + rng.uniform(0.38, 0.80)
    outbound = turn / rng.uniform(0.53, 0.84)
    inbound = turn / rng.uniform(0.73, 1.05)
    delay = max(0.2, 0.3 + x/0.55 - outbound - inbound*(turn-start)/turn + rng.uniform(-0.25, 0.25))
    stride = rng.uniform(0.06, 0.34)
    return actor(
        "arc", x, -sign * start, hx, hy,
        [0, delay, delay + 0.72 * outbound, delay + outbound, delay + outbound + 0.62 * inbound,
         delay + outbound + inbound],
        [[0, 0], [0, 0], [0.55 * stride, sign * 0.82 * turn], [stride, sign * turn],
         [-0.37 * stride, sign * 0.32 * turn], [-1.15 * stride, -sign * 0.16]],
    )


def curriculum_case(rng, family, index, *, short_exit=False, static_pattern=None):
    length, span = rng.uniform(6.7, 9.3), rng.uniform(2.3, 3.0)
    start = [0.0, float(rng.uniform(-0.13, 0.13)), float(rng.uniform(-0.16, 0.16))]
    goal_y = 0.0
    extension = rng.uniform(0.9, 1.7)
    if short_exit:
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
                gap = rectangle_clearances(candidate, 1.20*FOOTPRINT, center, half, yaw).min()
                if gap > 0.035 and footprint_boundary_clearance(candidate, limits, 1.20*FOOTPRINT) > 0.07:
                    start = candidate.tolist()
                    break
        return dict(name=f"egress_{index}", family=family, pattern="short_exit", start=start,
                    goal=goal, length=goal[0], limits=limits, occlusion=True, objects=boxes)
    if family == "static_clutter":
        count = 4 if index % 4 else 2
        if (index % 3 == 0 if static_pattern is None else static_pattern == "narrow_gaps"):
            boxes = gapped_walls(rng, 2 + index % 2, length, span, rng.uniform(0.95, 1.35), 0.19)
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
        length = rng.uniform(8.2, 10.4)
        boxes = [crossing(rng, "crossing_1", rng.uniform(1.6, 2.9), rng.uniform(0.35, 0.80), stalled=stalled),
                 wall("wall_1", rng.uniform(3.9, 5.2), rng.choice((-1, 1)) * 0.72, 0.19, 0.75)]
        if not stalled:
            boxes.append(crossing(rng, "crossing_2", rng.uniform(5.7, 7.5), rng.uniform(0.35, 0.80),
                                  period_phase=True))
        pattern = "stalled" if stalled else "cross"
    elif family == "returning_and_rear":
        pattern = ("arc", "rear", "cut_in")[index % 3]
        mover = encounter(rng, pattern, rng.uniform(1.50, 2.58), rear_speed=(1.00, 1.32),
                           calibrated_launch=(pattern == "rear" and (index // 3) % 2 == 0))
        boxes = [mover,
                 wall("wall_1", 0.54 * length, rng.choice((-1, 1)) * 0.60, 0.19, 0.67),
                 wall("wall_2", 0.76 * length, rng.choice((-1, 1)) * 0.60, 0.17, 0.61)]
    else:
        length = rng.uniform(9.8, 15.2)
        n, m = rng.integers(4, 6), rng.integers(3, 5)
        boxes = alternating_walls(rng, n, length, rng.uniform(1.15, 1.60), 0.22)
        for j in range(m):
            x = length * (j + 1) / (m + 1) + rng.uniform(-0.35, 0.35)
            moving = encounter(rng, "arc", x) if j == m - 1 else crossing(
                rng, f"crossing_{j + 1}", x, rng.uniform(0.35, 0.80), period_phase=True
            )
            boxes.append(moving)
        pattern = "mixed"
    return dict(
        name=f"{family}_{index}", family=family, pattern=pattern, start=start, goal=[length, goal_y, 0.0],
        length=length, limits=[-1.95, length + extension, -span, span], occlusion=True, objects=boxes,
    )


def curriculum_batch(seed, stage, round_index, count):
    rng = np.random.default_rng(np.random.SeedSequence([TRAIN_LAYOUT_BASE, seed, stage, round_index]))
    if stage == 0:
        cases = []
        n_empty, n_single = round(0.25*count), round(0.40*count)
        patterns = ["empty"]*n_empty + ["single"]*n_single
        patterns.extend("double" if i % 2 else "slow_cross" for i in range(count-len(patterns)))
        for i, pattern in enumerate(rng.permutation(patterns)):
            length = rng.uniform(0.65, 2.2) if pattern == "empty" else rng.uniform(3.2, 5.2)
            side = rng.choice((-1, 1))
            boxes = []
            if pattern in ("single", "double"):
                boxes.append(wall("first", 0.42*length, side*rng.uniform(0.22, 0.78), 0.15, 0.30))
                if pattern == "double":
                    boxes.append(wall("second", 0.76*length, -side*rng.uniform(0.45, 0.85), 0.14, 0.40))
            elif pattern == "slow_cross":
                boxes.append(crossing(rng, "mover", 0.52*length, rng.uniform(0.23, 0.37)))
            cases.append(dict(name=f"warm_{round_index}_{i}", family="warmup", pattern=pattern,
                              start=[0., 0., rng.uniform(-0.14, 0.14)], goal=[length, rng.uniform(-0.16, 0.16), 0.],
                              length=length, limits=[-1.6, length+1.5, -2.5, 2.5], occlusion=True, objects=boxes))
        return cases, rng
    # Rehearse earlier families as later traffic is introduced.
    focus = (FAMILIES[:2], FAMILIES[2:3], FAMILIES[3:4], FAMILIES[4:])[stage - 1]
    choices = FAMILIES[:stage + 1]
    result = []
    if stage == 4:
        # Balanced Stage-4 mixture (40% dense_mixed, 15% each earlier family) prevents forgetting narrow doors & rear.
        probs = [0.15, 0.15, 0.15, 0.15, 0.40]
        families = list(rng.choice(FAMILIES, size=count, p=probs))
    else:
        families = [rng.choice(choices if rng.random() < 0.35 else focus) for _ in range(count)]
    n = families.count("static_clutter")
    a, b = round(0.40*n), round(0.75*n)
    patterns = iter(rng.permutation(["narrow_gaps"]*a + ["staggered"]*(b-a) + ["short_exit"]*(n-b)))
    for i, family in enumerate(families):
        pattern = next(patterns) if family == "static_clutter" else None
        result.append(curriculum_case(rng, family, i + count * round_index, short_exit=pattern == "short_exit",
                                      static_pattern=pattern))
    # Expose later doors as episode starts so sparse early failures cannot
    # starve their policy gradients. Validation and physical runs start as specified.
    for case in result:
        if case["pattern"] not in ("staggered", "narrow_gaps") or rng.random() >= 0.30:
            continue
        boxes = case["objects"]
        center = np.array([b["center"] for b in boxes])
        half = np.array([b["half_size"] for b in boxes])
        yaw = np.array([b["yaw"] for b in boxes])
        # Keep the last wall ahead of a restart. A lane starting beyond the
        # finish would emit a success at every reset for the whole rollout.
        last_station = center[:, 0].max()
        for _ in range(12):
            candidate = np.array([rng.uniform(0.2*case["length"], last_station-0.55), rng.uniform(-1.1, 1.1),
                                  rng.uniform(-0.65, 0.65)])
            if rectangle_clearances(candidate, 1.20*FOOTPRINT, center, half, yaw).min() > 0.07:
                case["start"] = candidate.tolist()
                break
    return result, rng


def validation_suite(pairs_per_family=4):
    rng = np.random.default_rng(VALIDATION_LAYOUT_SEED)
    cases = []
    for family in FAMILIES:
        for i in range(pairs_per_family):
            pattern = "narrow_gaps" if i % 2 == 0 else "staggered"
            base = curriculum_case(rng, family, i, static_pattern=pattern)
            for sign, side in ((1, "L"), (-1, "R")):
                cases.append(mirror(base, sign, f"val_{family}_{i + 1:02d}_{side}"))
    return cases, rng


def heldout_suite(layout_seed=HELDOUT_LAYOUT_SEED):
    """Ten independent layouts per family, each evaluated with its reflection."""
    cases = []
    for family_index, family in enumerate(FAMILIES):
        for index in range(10):
            rng = np.random.default_rng(np.random.SeedSequence([layout_seed, family_index, index]))
            length = rng.uniform(8.7, 10.3)
            span = rng.uniform(2.50, 3.15)
            deadline = 42.0
            if family == "static_clutter":
                length = rng.uniform(9.8, 11.9)
                gap = rng.uniform(0.95, 1.35)
                if index < 5:
                    boxes = gapped_walls(rng, 2 + index % 2, length, span, gap, 0.21)
                    pattern = "shifted_apertures"
                else:
                    boxes = alternating_walls(rng, 4 + index % 3, length, gap, 0.21)
                    pattern = "staggered"
                deadline = 54.0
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
                    encounter(rng, pattern, rng.uniform(1.62, 2.56), rear_speed=(1.05, 1.30), calibrated_launch=True),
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
            case_seed = layout_seed + 100_000 + 100 * family_index + index
            for sign, side in ((1, "L"), (-1, "R")):
                cases.append(dict(
                    family=family, pair=pair, seed=case_seed, intent_seed=case_seed + 100_000,
                    deadline_s=deadline, spec=mirror(spec, sign, f"{pair}_{side}"),
                ))
    return cases
