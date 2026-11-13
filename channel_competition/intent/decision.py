"""Executable witnesses and bounded intent expression, separate from memory.

Costs are the public planner's mixed objective units, not seconds. Opportunity
means a checked candidate exists NOW; it is not a guarantee of full passage.
No actor phase, future observations or offline labels enter this module.
"""
import numpy as np

from .models import UNITS


OPPORTUNITY_FEATURES = (
    'executable', 'immediate', 'witness_wait', 'executable_cost_gap',
    'immediate_cost_gap', 'nominal_cost_gap', 'missed_opportunity',
    'uncertainty_fraction', 'backup_failure_fraction', 'conflict_fraction',
    'observation_quality', 'immediate_fraction',
)


def summarize_channels(identity, cost, feasible, nominal, near, backup, wait,
                       speeds, margin, count):
    """Each cost/clearance/wait triple belongs to ONE concrete realization."""
    summaries = []
    best_public = float(cost[feasible].min()) if feasible.any() else None
    for slot in range(count):
        ix = np.flatnonzero(identity == slot)
        finite = ix[np.isfinite(cost[ix])]
        executable = finite[feasible[finite]]
        immediate = executable[(wait[executable] <= 0)&(speeds[executable] > 0)]
        best_nominal = int(finite[np.argmin(cost[finite])]) if len(finite) else None
        witness = int(executable[np.argmin(cost[executable])]) if len(executable) else None
        now = int(immediate[np.argmin(cost[immediate])]) if len(immediate) else None
        conflict = nominal[ix] < margin
        uncertainty = (nominal[ix] >= margin)&(near[ix] < margin)
        summaries.append(dict(
            slot=slot, count=len(ix), executable_count=len(executable),
            immediate_count=len(immediate), nominal_candidate=best_nominal,
            nominal_cost=float(cost[best_nominal]) if best_nominal is not None else None,
            witness=witness, executable_cost=float(cost[witness]) if witness is not None else None,
            witness_wait_s=float(wait[witness]) if witness is not None else None,
            witness_nominal_clearance=float(nominal[witness]) if witness is not None else None,
            witness_bounded_clearance=float(near[witness]) if witness is not None else None,
            immediate_candidate=now, immediate_cost=float(cost[now]) if now is not None else None,
            status='executable' if witness is not None else ('conflict' if len(ix) and conflict.all() else 'unknown'),
            conflict_count=int(conflict.sum()), uncertainty_count=int(uncertainty.sum()),
            backup_failure_count=int((~backup[ix]).sum()), public_best_cost=best_public,
        ))
    return summaries


class OpportunityEvidence:
    """Shared causal trace: lost immediate options while alternatives exist.

    This is evidence about planning opportunities, not a claim that an unseen
    object has left. It never clears the historical neural state. The time
    constant equals the common planner's trusted interval, supplied by caller.
    """
    def __init__(self):
        self.pressure = np.zeros(UNITS)

    def update(self, summaries, quality, dt, horizon=1.2):
        features = np.zeros((UNITS, len(OPPORTUNITY_FEATURES)), dtype=np.float32)
        immediate = np.zeros(UNITS, dtype=bool)
        active = np.zeros(UNITS, dtype=bool)
        for row in summaries:
            immediate[row['slot']] = row['immediate_count'] > 0
            active[row['slot']] = True
        contrary = active&(~immediate)&immediate.any()
        self.pressure += (1-np.exp(-dt/horizon))*(contrary-self.pressure)
        self.pressure[~active] = 0.
        for row in summaries:
            j, count = row['slot'], max(1, row['count'])
            baseline = row['public_best_cost']
            def gap(key):
                v = row[key]
                return np.clip((v-baseline)/3., -1., 4.) if v is not None and baseline is not None else 4.
            features[j] = [row['executable_count'] > 0, immediate[j],
                min(4., (row['witness_wait_s'] or 0.)/1.6), gap('executable_cost'),
                gap('immediate_cost'), gap('nominal_cost'), self.pressure[j],
                row['uncertainty_count']/count, row['backup_failure_count']/count,
                row['conflict_count']/count, quality, row['immediate_count']/count]
        return features


def rank_checked(cost, feasible, identity, default, priority, budget, retain_default=False):
    """All checked actions compete. A zero residual is EXACTLY the old choice.

    A public decision to continue a feasible retained route is a handoff
    boundary, not another identity vote. When the public planner releases that
    route, all feasible actions participate in a new decision. Learned
    preferences can only spend `budget` public cost units; costs never saturate.
    Independent preparation/reverse/hold candidates get zero neural bonus and
    remain in the same competition. All-infeasible recovery is untouched.
    """
    if not feasible.any():
        return default
    if retain_default:
        return default
    minimum = float(cost[feasible].min())
    objective = cost.copy()
    represented = identity >= 0
    objective[represented] -= budget*np.clip(priority[identity[represented]], 0., 1.)
    # Also preserve zero-residual equivalence for callers with a soft credit.
    objective[default] -= max(0., cost[default]-minimum)
    objective[~feasible] = np.inf
    best = int(np.argmin(objective))
    return default if objective[default] <= objective[best]+1e-9 else best
