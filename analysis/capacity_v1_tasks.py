"""Frozen synthetic visual-feature tasks; targets never enter neural inputs."""
import numpy as np

TASKS = ("T1", "T1F", "T2", "T3")
CONDITIONS = ("clean", "noise", "dropout")
PORTS = ("LC4_L", "LC4_R", "LPLC2_L", "LPLC2_R")
DT = 0.005


def calibration_pattern(port_sizes, active, level):
    x = np.zeros((200, sum(port_sizes)), dtype=np.float32)
    offset = np.r_[0, np.cumsum(port_sizes)]
    for p in active:
        x[40:160, offset[p]:offset[p + 1]] = level
    return x


def scenes(task, count, seed, split):
    rng = np.random.default_rng(seed)
    records, profiles = [], []
    for j in range(count):
        record = dict(task=task, split=split, scene=j, unit=j // 2 if task != "T3" else j)
        x = np.zeros((280 if task == "T3" else 200, 4), dtype=np.float32)
        if task in ("T1", "T1F", "T2"):
            label = 1 if j % 2 == 0 else -1
            if j % 2 == 0:
                if task == "T1":
                    m, d = rng.uniform(.3, .7), rng.choice([.1, .2])
                    positive = np.tile([m - d / 2, m + d / 2, m - d / 2, m + d / 2], (120, 1))
                elif task == "T2":
                    margin = int(rng.choice([4, 8]))
                    b = np.r_[rng.permutation([1] * ((14 + margin) // 2) +
                                              [-1] * ((14 - margin) // 2)), [1, -1]]
                    positive = np.zeros((100, 4), dtype=np.float32)
                    positive[:80, [0, 2]] = (.5 - .2 * np.repeat(b, 5))[:, None]
                    positive[:80, [1, 3]] = (.5 + .2 * np.repeat(b, 5))[:, None]
                    positive[80:] = .5
                else:
                    pair = j // 2
                    conflict = bool((pair // 2) % 2)
                    reliable = pair % 2
                    z = (.15, .30)[(pair // 4) % 2]
                    observations = np.empty((24, 2))
                    observations[:, reliable] = z + rng.normal(0, .03, 24)
                    observations[:, 1 - reliable] = (-z if conflict else z) + rng.normal(0, .30, 24)
                    observations = np.clip(observations, -.95, .95)
                    positive = np.zeros((120, 4), dtype=np.float32)
                    for stream in (0, 1):
                        delta = np.repeat(observations[:, stream], 5)
                        positive[:, 2 * stream] = .5 - delta / 2
                        positive[:, 2 * stream + 1] = .5 + delta / 2
                    fusion_meta = dict(conflict=conflict, reliable_stream=("LC4", "LPLC2")[reliable], z=z)
            if task == "T2":
                value = positive.copy()
                if label < 0:
                    value[:70] = value[:70, [1, 0, 3, 2]]
                x[40:140] = value
                record.update(margin=margin, read_index=139, label=label, score_end=200)
            else:
                x[40:160] = positive if label > 0 else positive[:, [1, 0, 3, 2]]
                record.update(read_index=159, label=label, score_end=200)
                if task == "T1":
                    record.update(mean_evidence=float(m), contrast=float(d))
                if task == "T1F":
                    record.update(fusion_meta)
        else:
            t = (np.arange(280) + 1) * DT
            positive = j < count // 2
            if positive:
                q, tc = float(rng.uniform(.02, .12)), float(rng.uniform(.85, 1.20))
                end = tc - .05
            elif j < 3 * count // 4:
                q, tc, end = 0.0, 0.0, 1.35
                angle = float(rng.uniform(np.deg2rad(30), np.deg2rad(120)))
            else:
                q, tc, end = float(rng.uniform(.2, 1.0)), float(rng.uniform(2.5, 4.0)), 1.35
            mask = (t >= .2) & (t <= end)
            if q:
                delta = tc - t[mask]
                theta = 2 * np.arctan(q / delta)
                speed = 2 * q / (delta ** 2 + q ** 2)
            else:
                theta, speed = np.full(mask.sum(), angle), np.zeros(mask.sum())
            x[np.ix_(mask, [0, 1])] = np.clip(speed[:, None] / (4 * np.pi), 0, 1)
            x[np.ix_(mask, [2, 3])] = np.clip(theta[:, None] / np.pi, 0, 1)
            record.update(label=int(positive), tc=tc if positive else None, geometry_q=q,
                          score_end=float(end), read_index=-1)
        records.append(record)
        profiles.append(x)
    return records, profiles


def perturb(profile, record, condition, port_sizes):
    """Share noise/masks within mirror pairs, including the common T2 suffix."""
    x = np.repeat(profile, port_sizes, axis=1).astype(np.float32)
    if condition == "clean":
        return x
    task_id = TASKS.index(record["task"])
    unit = record["unit"]
    seed = (20261111 if condition == "noise" else 20261112) + task_id * 10000 + unit
    rng = np.random.default_rng(seed)
    time = (np.arange(len(x)) + 1) * DT
    end = record["score_end"] if record["task"] == "T3" else (.7 if record["task"] == "T2" else .8)
    active = (time > .2) & (time <= end)
    if condition == "noise":
        noise = np.repeat(rng.normal(0, .15, (int(np.ceil(len(x) / 5)), x.shape[1])), 5, axis=0)[:len(x)]
        x[active] = np.clip(x[active] + noise[active], 0, 1)
    else:
        lo, hi = {"T1": (.7, .8), "T1F": (.7, .8), "T2": (.5, .6), "T3": (.65, .75)}[record["task"]]
        window = (time > lo) & (time <= hi)
        offset = 0
        for n in port_sizes:
            columns = offset + rng.choice(n, int(round(.25 * n)), replace=False)
            x[np.ix_(window, columns)] = 0
            offset += n
    return x


def port_means(x, sizes):
    cuts = np.r_[0, np.cumsum(sizes)]
    return np.stack([x[:, cuts[i]:cuts[i + 1]].mean(axis=1) for i in range(4)], axis=1)


def side_pool(ports):
    return (ports[:, :2] + ports[:, 2:]) / 2


def filtered(values, tau=.25):
    result = np.zeros_like(values)
    state = np.zeros(values.shape[1])
    alpha = 1 - np.exp(-DT / tau)
    for j, value in enumerate(values):
        state += alpha * (value - state)
        result[j] = state
    return result


def reference(ports, record):
    task = record["task"]
    if task == "T1":
        pooled = side_pool(ports)
        return pooled[:, 1] - pooled[:, 0]
    if task == "T2":
        delta = side_pool(ports)[:, 1] - side_pool(ports)[:, 0]
        result = np.zeros(len(ports))
        result[40:120] = np.cumsum(delta[40:120]) / 80
        result[120:] = result[119]
        return result
    if task == "T1F":
        result = np.zeros(len(ports))
        for j in range(40, len(ports)):
            observed = ports[40:min(j + 1, 160):5]
            d = np.stack([observed[:, 1] - observed[:, 0], observed[:, 3] - observed[:, 2]], axis=1)
            weight = 1 / np.maximum(d.var(axis=0), .0001)
            result[j] = float(np.dot(weight, d.mean(axis=0)) / weight.sum())
        return result
    theta = np.pi * ports[:, 2:].mean(axis=1)
    speed = 4 * np.pi * ports[:, :2].mean(axis=1)
    tau = np.full(len(ports), np.inf)
    np.divide(np.sin(theta), speed, out=tau, where=speed > 0)
    return -tau


def alarm_outcome(score, record, threshold):
    time = (np.arange(len(score)) + 1) * DT
    mask = (time >= .2) & (time <= record["score_end"])
    alarms = np.flatnonzero(mask & (score >= threshold))
    first = float(time[alarms[0]]) if len(alarms) else None
    if record["label"]:
        ok = first is not None and record["tc"] - .30 <= first <= record["tc"] - .10
    else:
        ok = first is None
    return dict(success=int(ok), first_alarm=first, alarm=int(first is not None))


def fit_alarm(scores, records):
    """Exact candidate search; first-crossing correctness reduces to interval bounds."""
    finite = np.concatenate([s[np.isfinite(s)] for s in scores])
    unique = np.unique(finite)
    candidates = np.r_[-np.inf, (unique[:-1] + unique[1:]) / 2, np.inf]
    positive, negative = [], []
    for score, r in zip(scores, records):
        t = (np.arange(len(score)) + 1) * DT
        mask = (t >= .2) & (t <= r["score_end"])
        if r["label"]:
            before = mask & (t < r["tc"] - .30)
            timely = mask & (t >= r["tc"] - .30) & (t <= r["tc"] - .10)
            early_max = np.max(score[before], initial=-np.inf)
            ontime_max = np.max(score[timely], initial=-np.inf)
            positive.append((candidates > early_max) & (candidates <= ontime_max))
        else:
            negative.append(candidates <= np.max(score[mask], initial=-np.inf))
    hit, false = np.mean(positive, axis=0), np.mean(negative, axis=0)
    allowed = np.flatnonzero(false <= .05 + 1e-12)
    best = allowed[np.flatnonzero(hit[allowed] == hit[allowed].max())[-1]]
    return float(candidates[best]), dict(calibration_hit=float(hit[best]), calibration_false_alarm=float(false[best]))
