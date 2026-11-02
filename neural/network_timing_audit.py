"""Observe stage inputs/time/readouts; legacy stepping remains byte-equivalent."""
import time
import numpy as np

POLICIES = ('legacy_100ms', 'aligned_50ms')

class NetworkTimingAudit:
    def __init__(self, control_dt, policy='legacy_100ms', full_inputs=False):
        if policy not in POLICIES:
            raise ValueError('Unknown network_time_policy: '+policy)
        self.control_dt = float(control_dt)
        self.policy = policy
        self.full_inputs = bool(full_inputs)
        self.calls = []
        self.readouts = {}

    def steps(self, network_dt):
        if self.policy == 'legacy_100ms':
            return max(1, int(self.control_dt / network_dt))
        target = self.control_dt / 2 / network_dt
        if not np.isfinite(target) or target < 1 or abs(target-round(target)) > 1e-9:
            raise ValueError('Aligned two-stage timing requires control_dt/2 to be an integer network step')
        return int(round(target))

    def advance(self, phase, role, net, ext, components):
        n = self.steps(net.dt)
        x = np.ascontiguousarray(ext)
        info = dict(dtype=str(x.dtype), shape=list(x.shape),
                    nonzero=int(np.count_nonzero(x)), minimum=float(x.min()), maximum=float(x.max()), total=float(x.sum()))
        if self.full_inputs:
            info['values'] = x.tolist()
        started = time.perf_counter()
        net.step(ext, n=n)
        elapsed = time.perf_counter()-started
        offset = sum(c['model_time_s'] for c in self.calls if c['role']==role)
        self.calls.append(dict(phase=phase,role=role,steps=n,network_dt_s=float(net.dt),
                               model_start_s=offset,model_end_s=offset+n*net.dt,
                               model_time_s=n*net.dt,net_step_wall_s=elapsed,input=info,components=components))

    def readout(self, phase, o, net, groups, reference=None):
        self.readouts[phase] = dict(main_model_time_since_tick_start_s=sum(c['model_time_s'] for c in self.calls if c['role']=='main'), circuit=dict(o),group_mean={k:float(net.r[idx].mean()) for k,idx in groups.items()})
        if reference is not None:
            self.readouts[phase]['reference_group_mean'] = {k:float(reference.r[idx].mean()) for k,idx in groups.items()}

    def snapshot(self):
        roles = ['main', 'reference'] + sorted({c['role'] for c in self.calls} - {'main', 'reference'})
        totals = {role:sum(c['model_time_s'] for c in self.calls if c['role']==role) for role in roles}
        return dict(policy=self.policy,model_clock_scope='within_this_control_tick; main/reference independent',control_dt_s=self.control_dt,calls=self.calls,readouts=self.readouts,
                    model_time_by_network_s=totals,main_model_control_ratio=totals['main']/self.control_dt,
                    net_steps_wall_s=sum(c['net_step_wall_s'] for c in self.calls),
                    wall_measurement_scope='network step calls only; excludes controller, diagnostics and publishing',
                    decisions=dict(obstacle_and_mdn='sense',dna02_display_and_network_steer='direction',
                                   final_steering='CXSteering.motor, then engineering guards'))
