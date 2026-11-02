"""Outcome definitions from experiment_plan section 11, independent of ROS."""
from collections import Counter
import math
import numpy as np

def passed_openings(rows, openings):
    """M2 requires crossing the three saved gaps in order, rather than bypassing walls."""
    next_opening = 0
    for before, after in zip(rows, rows[1:]):
        if next_opening == len(openings):
            break
        opening = openings[next_opening]
        if before['x'] <= opening['x'] < after['x']:
            fraction = (opening['x']-before['x'])/(after['x']-before['x'])
            y = before['y']+fraction*(after['y']-before['y'])
            if abs(y-opening['center_y']) > opening['width']/2:
                return False
            next_opening += 1
    return next_opening == len(openings)

def summarize(rows, decisions, contact, status, horizon, arrival, hold_passed,
              event, raw_scan_stamps, forwarded_scan_stamps, end, trial_valid):
    success = bool(trial_valid and status == 'arrived' and arrival is not None and
                   arrival <= horizon and hold_passed is True and contact['contact_episodes'] == 0)
    trajectory = [r for r in rows if arrival is None or r['elapsed'] <= arrival]
    path = sum(math.hypot(b['x']-a['x'], b['y']-a['y']) for a, b in zip(trajectory, trajectory[1:]))
    stagnant = sum(max(0., b['stamp']-a['stamp']) for a, b in zip(trajectory, trajectory[1:])
                   if a['speed'] < .01 and abs(a['omega']) < .02)
    reasons = Counter(d['reason'] for d in decisions)
    computes = [d['compute_s'] for d in decisions if 'compute_s' in d]
    restoration = event['actual_restore_s']
    recovery_motion = goal_progress = None
    if restoration is not None:
        after = [r for r in rows if r['stamp'] >= restoration]
        moved = 0.
        for a, b in zip(after, after[1:]):
            moved += math.hypot(b['x']-a['x'], b['y']-a['y'])
            if moved >= .10:
                recovery_motion = b['stamp']-restoration
                break
        window = [r for r in after if r['stamp'] <= restoration+5. and (arrival is None or r['elapsed'] <= arrival)]
        if window and (end >= restoration+5. or arrival is not None):
            goal_progress = window[0]['distance']-window[-1]['distance']
    phases = {}
    for label in ('before', 'during', 'after'):
        def belongs(d):
            stamp = d.get('frame_stamp', -math.inf)
            begun = event['actual_start_s']
            return ((begun is None or stamp < begun) if label == 'before' else
                    begun is not None and stamp >= begun and (restoration is None or stamp < restoration) if label == 'during' else
                    restoration is not None and stamp >= restoration)
        chosen = [d for d in decisions if belongs(d)]
        counts = Counter(d['reason'] for d in chosen)
        phases[label] = dict(frames=len(chosen), model_calls=sum(bool(d.get('activity', {}).get('model_called')) for d in chosen),
                             reason_fraction={k: v/len(chosen) for k, v in counts.items()})
    return dict(success=int(success), failure_reason=None if success else status if trial_valid else 'infrastructure_failure',
                contact_episode_count=contact['contact_episodes'], collision=int(contact['contact_episodes'] > 0),
                arrival_time=arrival, time_cost=arrival if success else horizon,
                stagnant_time_s=stagnant, successful_path_length_m=path if success else None,
                decision_reasons=dict(reasons), protection_reason_fraction={k: v/max(1,len(decisions)) for k, v in reasons.items()},
                compute_p95_s=float(np.quantile(computes,.95)) if computes else None,
                compute_deadline_fraction=reasons['compute_deadline']/max(1,len(decisions)),
                perturbation=event, recovery_motion_s=recovery_motion, recovery_motion_observed=recovery_motion is not None,
                goal_progress_5s=goal_progress, phase_control=phases,
                scan_streams=dict(raw_count=len(raw_scan_stamps), forwarded_count=len(forwarded_scan_stamps),
                                  raw_max_gap_s=max(np.diff(raw_scan_stamps),default=0.),
                                  forwarded_max_gap_s=max(np.diff(forwarded_scan_stamps),default=0.)))
