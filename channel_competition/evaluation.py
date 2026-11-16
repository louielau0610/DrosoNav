"""Independent physical task metrics and descriptive neural motion diagnostics."""
import numpy as np
from common.go2.localization import DT, wrap
from common.go2.geometry import footprint_boundary_clearance


def episode_metrics(a, course, contact, reported, elapsed, deadline):
    """A first physical arrival is an event; observed declaration is separate."""
    completed = bool(a['true_arrival'].any())
    margin_warning = a['clearance'] < .05
    boundary_gap = footprint_boundary_clearance(a['pose'], course.limits)
    violated = (boundary_gap < 0.) | (a['tilt'] > .35)
    legacy_violated = margin_warning | (a['tilt'] > .35)
    fallen = bool(a['height'].min() < .22 or a['tilt'].max() > .7)
    length = float(np.linalg.norm(np.diff(a['pose'][:, :2], axis=0), axis=1).sum())
    return dict(completed=completed, safe_completed=bool(completed and not contact.collided and not violated.any()),
        reported_complete=reported, collision=bool(contact.collided), collision_contact_seconds=contact.contact_steps*.001,
        safety_violation=bool(contact.collided or violated.any()), safety_violation_fraction=float(violated.mean()), fallen=fallen,
        clearance_margin_warning=bool(margin_warning.any()),
        legacy_buffered_safe_completed=bool(completed and not contact.collided and not legacy_violated.any()),
        legacy_buffered_safety_violation=bool(legacy_violated.any()),
        footprint_boundary_violation=bool((boundary_gap < 0.).any()),
        min_footprint_boundary_gap_m=float(boundary_gap.min()),
        tilt_violation=bool((a['tilt'] > .35).any()),
        collision_free_completed=bool(completed and not contact.collided),
        physical_event_free_completed=bool(completed and not contact.collided
            and not (boundary_gap < 0.).any() and not (a['tilt'] > .35).any()),
        safety_metric_scope='safe_completed excludes actual contact, map crossing and excessive tilt. Conservative-footprint margin warnings do not invalidate success; old buffered labels are explicitly legacy. safety_violation_fraction describes boundary/tilt samples; contact duration is recorded independently at 1 kHz.',
        elapsed_s=elapsed, arrival_s=elapsed if completed else None, penalized_time_s=elapsed if completed else deadline,
        path_length_m=length,
        path_efficiency=float(min(1., np.linalg.norm(course.goal[:2]-a['pose'][0, :2])/max(length, .001))) if completed else None,
        min_clearance_m=float(a['clearance'].min()),
        final_position_error_m=float(np.linalg.norm(a['pose'][-1, :2]-course.goal[:2])),
        final_heading_error_rad=abs(float(wrap(a['pose'][-1, 2]-course.goal[2]))),
        final_translation_speed_mps=float(a['true_speed_mps'][-1]),
        heading_rmse_rad=float(np.sqrt(np.mean(a['heading_error']**2))),
        speed_rmse_mps=float(np.sqrt(np.mean(a['speed_error']**2))), max_tilt_rad=float(a['tilt'].max()),
        control_samples=len(a['time']), state_neural_mean_ms=float(a['latency_ms'].mean()),
        state_neural_p95_ms=float(np.quantile(a['latency_ms'], .95)))


def motion_metrics(row):
    with np.load(row['source']) as a:
        goal = np.asarray(row['spec'].get('goal', [row['spec'].get('length', 8.), 0., 0.]))
        distance = np.linalg.norm(a['pose'][:, :2]-goal[:2], axis=1)
        navigation = a['mode'] != 4
        def reversals(values):
            significant = values[abs(values) > .1]
            return int((significant[1:]*significant[:-1] < 0).sum())
        quality = dict(safe_task_time_s=row['elapsed_s'] if row['safe_completed'] else None,
            navigation_command_turn_reversals=reversals(a['command'][navigation, 1]),
            whole_episode_command_turn_reversals=reversals(a['command'][:, 1]),
            navigation_angular_travel_rad=float((abs(np.diff(np.unwrap(a['pose'][:, 2])))*(navigation[1:]&navigation[:-1])).sum()),
            control_overrun_fraction=float((a['latency_ms'] > DT*1000).mean()),
            minimum_true_goal_distance_m=float(distance.min()), final_true_goal_distance_m=float(distance[-1]),
            scope='Per-episode description, not a success substitute. Reversals ignore rates <= 0.1 rad/s; unsafe/incomplete time is missing.',
            command_source=('Neural motor cells' if row.get('controller_kind','neural')=='neural' else row['controller_kind'].upper())+
                '; physical policy receives exactly the recorded controller command.')
        if 'true_object_passages' in row:
            limits=row['spec'].get('limits',[-1.,goal[0]+1.3,-2.8,2.8])
            safe_prefix=np.logical_and.accumulate((footprint_boundary_clearance(a['pose'],limits)>=0.)&(a['tilt']<=.35))
            first_contact=min((event['physics_time_s'] for event in row['contact_events']),default=np.inf)
            passages={}
            for name,event in row['true_object_passages'].items():
                crossing=event['first_tail_clear_s']
                index=np.searchsorted(a['time']+DT,crossing,side='left') if crossing is not None else None
                passages[name]=bool(index is not None and index<len(safe_prefix) and safe_prefix[index]
                                    and first_contact>crossing)
            quality['safe_prefix_object_passages']=passages
            quality['passage_scope']='Tail clears the object plane with no prior contact, map crossing or tilt violation; margin warnings do not veto passage. Not a goal-success substitute.'
        # Historical videos start at the first recorded control state, t=0.06 s.
        window = (a['time'] >= 5.06-1e-8)&(a['time'] <= 10.06+1e-8)
        p = a['pose'][window]
        if len(p) > 1:
            quality['video_5_10_seconds'] = dict(
                true_goal_progress_m=float(distance[window][0]-distance[window][-1]),
                net_displacement_m=float(np.linalg.norm(p[-1, :2]-p[0, :2])),
                travel_m=float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum()),
                angular_travel_rad=float(abs(np.diff(np.unwrap(p[:, 2]))).sum()))
        width = round(1./DT)
        if len(a['pose']) > width:
            position = a['pose'][:, :2]
            travel = np.r_[0., np.cumsum(abs(np.diff(np.unwrap(a['pose'][:, 2]))))]
            small = np.linalg.norm(position[width:]-position[:-width], axis=1) < .06
            rotating = travel[width:]-travel[:-width] > .3
            far = distance[width:] > .5
            quality['rotating_without_progress_s'] = float((small&rotating&far).sum()*DT)
            quality['near_goal_rotating_with_little_displacement_s'] = float((small&rotating&~far).sum()*DT)
        return quality
