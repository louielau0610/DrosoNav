"""Fault-aligned and recovery-aligned E3 metrics; no success-by-survivor filtering."""
import numpy as np


def sustained_delay(time, mask, start, end, hold_seconds=0.10):
    """Return start of first sustained run; missing event is NaN and explicitly censored."""
    run = 0
    samples = int(round(hold_seconds / 0.02))
    for i in np.flatnonzero((time >= start) & (time < end)):
        run = run + 1 if mask[i] else 0
        if run >= samples:
            return float(time[i - samples + 1] - start), False
    return float("nan"), True


def transient_metrics(trace, case):
    onset, end, leg = (case["window"][k] for k in ("onset", "end", "leg"))
    t, body_t = trace["time"], trace["sample_time"]
    valid = trace["valid"].astype(bool)
    result = {}
    windows = {"pre": (0.84, onset), "fault": (onset, end), "recovery": (end, 6.4)}
    # Retain failures: unobserved time receives explicit, fixed error penalties.
    for name, (start, stop) in windows.items():
        mask = (body_t >= start) & (body_t < stop)
        yaw = np.where(valid, np.abs(trace["error"]), np.pi)
        speed = np.where(valid, np.abs(trace["speed_error"]), 0.5)
        result[f"{name}_heading_iae"] = float(0.02 * yaw[mask].sum())
        result[f"{name}_speed_iae"] = float(0.02 * speed[mask].sum())
        result[f"{name}_observed_seconds"] = float(0.02 * (mask & valid).sum())
    es, ep = trace["eta_s"], trace["eta_p"]
    any_deficit = (np.minimum(es, ep) < 0.82).any(axis=1)
    pre = (t >= 0.84) & (t < onset) & valid
    result["pre_false_alarm_fraction"] = float(any_deficit[pre].mean()) if pre.any() else float("nan")
    channel = 0 if case["condition"] == "brake_loss" else 1
    score = (es if channel == 0 else ep)[:, leg]
    fault = (t >= onset) & (t < end) & valid
    result["fault_eta_mean"] = float(score[fault].mean()) if fault.any() else float("nan")
    before_onset = np.flatnonzero((t < onset) & valid)
    result["id_preexisting_alarm"] = bool(len(before_onset) and score[before_onset[-1]] < 0.60)
    result["id_delay"], result["id_censored"] = sustained_delay(t, (score < 0.60) & valid, onset, end)
    if result["id_preexisting_alarm"]:
        result["id_delay"], result["id_censored"] = float("nan"), True
    before_release = np.flatnonzero((t < end) & valid)
    deficit_at_release = bool(len(before_release) and score[before_release[-1]] < 0.82)
    result["recovery_eligible"] = deficit_at_release and case["condition"] != "nominal"
    result["clear_before_release"] = not deficit_at_release and case["condition"] != "nominal"
    if result["recovery_eligible"]:
        result["eta_recovery_delay"], result["eta_recovery_censored"] = sustained_delay(
            t, (score >= 0.82) & valid, end, 6.4)
    else:
        result["eta_recovery_delay"], result["eta_recovery_censored"] = float("nan"), float("nan")
    post = (t >= end) & valid
    result["post_deficit_seconds"] = float(0.02 * (post & (score < 0.82)).sum())
    result["post_excited_seconds"] = float(0.02 * (
        post & (trace["excitation"][:, leg, channel] > 0.17)).sum())
    result["end_eta"] = float(score[np.flatnonzero(valid)[-1]])
    if case["condition"] == "nominal":
        whole = (t >= 0.84) & valid
        result["nominal_false_alarm_fraction"] = float(any_deficit[whole].mean())
        result["id_delay"] = float("nan")
        result["id_censored"] = False
    else:
        result["nominal_false_alarm_fraction"] = float("nan")
    return result


def paired_aftereffects(trace, nominal_trace, case):
    """Same-world nominal rollout is evaluator-only, never available to the controller."""
    t = trace["sample_time"]
    end = case["window"]["end"]
    post = (t >= end) & trace["valid"].astype(bool) & nominal_trace["valid"].astype(bool)
    yaw_delta = np.unwrap(trace["body"][:, 5]) - np.unwrap(nominal_trace["body"][:, 5])
    raw_delta = trace["raw_activity"] - nominal_trace["raw_activity"]
    healthy = [j for j in range(4) if j != case["window"]["leg"]]
    close = (np.abs(trace["error"] - nominal_trace["error"]) <= 0.05) & (
        np.abs(trace["speed_error"] - nominal_trace["speed_error"]) <= 0.03) & post
    delay, censored = sustained_delay(t, close, end, 6.4, hold_seconds=0.20)
    return dict(
        paired_tracking_recovery_delay=delay, paired_tracking_recovery_censored=censored,
        paired_post_yaw_difference_iae=float(0.02 * np.abs(yaw_delta[post]).sum()),
        paired_post_healthy_activity_difference=float(np.abs(raw_delta[post][:, healthy]).mean()) if post.any() else float("nan"),
        paired_post_observed_seconds=float(0.02 * post.sum()),
    )


def recovery_evidence_budget(trace, case, recovery_rate):
    """Minimum clean updates ignoring further negative errors: a necessary recovery bound."""
    t = trace["time"]
    valid = trace["valid"].astype(bool)
    leg, end = case["window"]["leg"], case["window"]["end"]
    channel = 0 if case["condition"] == "brake_loss" else 1
    score = trace["eta_s" if channel == 0 else "eta_p"][:, leg]
    initial = float(score[np.flatnonzero((t < end) & valid)[-1]])
    required = int(np.ceil(np.log((1 - 0.82) / (1 - initial)) / np.log(1 - recovery_rate))) if initial < 0.82 else 0
    available = int(trace["recovery_gate"][(t >= end) & valid, leg, channel].sum())
    return dict(eta_at_release=initial, minimum_clean_updates=required,
                actual_clean_updates=available,
                insufficient_even_without_new_negative_errors=available < required)
