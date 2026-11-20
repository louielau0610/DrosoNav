"""Independent physical task metrics and descriptive neural motion diagnostics."""

import numpy as np
from common.go2.localization import DT, wrap
from common.go2.geometry import footprint_boundary_clearance
from common.go2.completion import OBSTACLE_SUCCESS_MODE, obstacle_region_cleared


def episode_metrics(a, course, contact, reported, elapsed, deadline, success_mode=OBSTACLE_SUCCESS_MODE):
    """Success is safe obstacle-region traversal; marker entry is diagnostic.

    Old recordings may continue after traversal. Their success is evaluated at
    the first region-clear event; whole-record contact flags remain available.
    """
    objects = getattr(course, "objects", [])
    if success_mode == OBSTACLE_SUCCESS_MODE:
        centers = a.get("object_centers")
        if centers is None:
            centers = np.asarray([o["center"] for o in objects]).reshape(-1, 2)
        initial = course.object_centers(0.0) if hasattr(course, "object_centers") else centers
        cleared = obstacle_region_cleared(
            a["pose"],
            course.start,
            course.goal,
            centers,
            np.asarray([o["half_size"] for o in objects]).reshape(-1, 2),
            np.asarray([o.get("yaw", 0.0) for o in objects]),
            initial,
        )
    else:
        cleared = a["true_arrival"]
    indices = np.flatnonzero(cleared)
    completed = bool(len(indices))
    end = int(indices[0]) + 1 if completed else len(a["time"])
    completion_time = float(a["time"][end - 1] + DT) if completed else None
    first_contact = min(
        (e["physics_time_s"] for e in getattr(contact, "contact_events", [])), default=np.inf
    )
    contact_before_completion = bool(first_contact <= (completion_time if completed else elapsed))
    if not hasattr(contact, "contact_events"):
        contact_before_completion = bool(contact.collided)
    margin_warning = a["clearance"] < 0.05
    boundary_gap = footprint_boundary_clearance(a["pose"], course.limits)
    violated = (boundary_gap < 0.0) | (a["tilt"] > 0.35)
    legacy_violated = margin_warning | (a["tilt"] > 0.35)
    fallen = bool(a["height"].min() < 0.22 or a["tilt"].max() > 0.7)
    safe_completed = bool(completed and not contact_before_completion and not violated[:end].any())
    length = float(np.linalg.norm(np.diff(a["pose"][:end, :2], axis=0), axis=1).sum())
    arrival_indices = np.flatnonzero(a["true_arrival"])
    arrival_time = float(a["time"][arrival_indices[0]] + DT) if len(arrival_indices) else None
    return dict(
        completed=completed,
        safe_completed=safe_completed,
        success_mode=success_mode,
        obstacle_task=bool(objects),
        obstacle_passage_s=completion_time if success_mode == OBSTACLE_SUCCESS_MODE else None,
        completion_time_s=completion_time,
        collision_before_completion=contact_before_completion,
        reported_complete=reported,
        collision=bool(contact.collided),
        collision_contact_seconds=contact.contact_steps * 0.001,
        safety_violation=bool(contact.collided or violated.any()),
        safety_violation_fraction=float(violated.mean()),
        fallen=fallen,
        clearance_margin_warning=bool(margin_warning.any()),
        legacy_buffered_safe_completed=bool(
            completed and not contact_before_completion and not legacy_violated[:end].any()
        ),
        legacy_buffered_safety_violation=bool(legacy_violated.any()),
        footprint_boundary_violation=bool((boundary_gap < 0.0).any()),
        min_footprint_boundary_gap_m=float(boundary_gap.min()),
        tilt_violation=bool((a["tilt"] > 0.35).any()),
        collision_free_completed=bool(completed and not contact_before_completion),
        physical_event_free_completed=safe_completed,
        safety_metric_scope="Success: tail clears initial obstacle-region exit and all current obstacles before any actual contact, map crossing or excessive tilt. Goal distance and stopping do not count. Empty scenes are not obstacle tasks. Whole-record contact/margin fields remain diagnostic; post-passage events in historical records do not retroactively change the prefix result.",
        elapsed_s=elapsed,
        arrival_s=arrival_time,
        penalized_time_s=completion_time if safe_completed else deadline,
        path_length_m=length,
        path_efficiency=float(
            min(1.0, np.linalg.norm(a["pose"][end - 1, :2] - a["pose"][0, :2]) / max(length, 0.001))
        )
        if completed
        else None,
        min_clearance_m=float(a["clearance"].min()),
        final_position_error_m=float(np.linalg.norm(a["pose"][-1, :2] - course.goal[:2])),
        final_heading_error_rad=abs(float(wrap(a["pose"][-1, 2] - course.goal[2]))),
        final_translation_speed_mps=float(a["true_speed_mps"][-1]),
        heading_rmse_rad=float(np.sqrt(np.mean(a["heading_error"] ** 2))),
        speed_rmse_mps=float(np.sqrt(np.mean(a["speed_error"] ** 2))),
        max_tilt_rad=float(a["tilt"].max()),
        control_samples=len(a["time"]),
        state_neural_mean_ms=float(a["latency_ms"].mean()),
        state_neural_p95_ms=float(np.quantile(a["latency_ms"], 0.95)),
    )
