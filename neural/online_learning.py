"""Opt-in bounded R-STDP and deterministic, conservative speed selection.

Weights are source-row/target-column. Only existing excitatory edges into
PFL3 may change; optional runtime persistence lives in weight_checkpoint.py.
"""
import numpy as np


class OnlineLearning:
    def __init__(self, net, targets, weight_learning=True, speed_selection=True, reward_mode="legacy", v_max=.22, w_max=1.):
        from reward_ablation import MODES
        if reward_mode not in MODES:raise ValueError('Unknown online reward mode')
        if reward_mode!='legacy' and speed_selection:raise ValueError('Reward ablations require speed selection disabled')
        if not np.isfinite([v_max,w_max]).all() or min(v_max,w_max)<=0:raise ValueError('Reward reference speeds must be positive/finite')
        self.reward_mode=reward_mode;self.v_max=float(v_max);self.w_max=float(w_max)
        self.previous_turn=None
        self.weight_learning = bool(weight_learning)
        self.speed_selection = bool(speed_selection)
        self.changed_steps = 0
        self.net = net
        mask = np.zeros(net.n, dtype=bool)
        mask[np.asarray(targets, dtype=int)] = True
        self.pre, self.post = np.where((net.W > 0) & mask[None, :])
        self.base = net.W[self.pre, self.post].copy()
        self.trace = np.zeros(net.n)
        self.eligibility = np.zeros(len(self.pre))
        self.pending = None
        self.previous = None
        self.values = np.zeros(3)
        self.visits = np.zeros(3, dtype=int)
        self.action = 0
        self.scales = np.array([1., .85, .7])
        self.memory = 0.
        self.updates = 0

    def diagnostics(self):
        delta = self.net.W[self.pre, self.post] - self.base
        return dict(weight_learning=self.weight_learning, speed_selection=self.speed_selection,
                    changed_steps=self.changed_steps, changed_edges=int(np.count_nonzero(delta)),
                    max_relative_weight_change=float(np.max(np.abs(delta / self.base))) if len(delta) else 0.,
                    weight_delta_l1=float(np.sum(np.abs(delta))),
                    eligibility_l1=float(np.sum(np.abs(self.eligibility))),
                    plastic_edges=len(self.base))

    def clear(self):
        if getattr(self, "record_events", False):
            self.segment_id = getattr(self, "segment_id", 0) + 1
        self.trace.fill(0)
        self.eligibility.fill(0)
        self.pending = self.previous = None
        self.memory = 0.
        self.previous_turn = None
        self.action = 0

    def spikes(self, spikes, dt):
        self.trace *= np.exp(-dt / .02)
        self.eligibility *= np.exp(-dt / .5)
        self.eligibility += (self.trace[self.pre] * spikes[self.post]
                             - 1.05 * spikes[self.pre] * self.trace[self.post])
        np.clip(self.eligibility, -5., 5., out=self.eligibility)
        self.trace += spikes

    def feedback(self, now, distance, goal, safe, measured_speed, heading=None, desired=None):
        """Credit the preceding interval; invalid intervals discard all traces."""
        if getattr(self, "record_events", False):
            self.credit_event = None
        data = np.array([now, distance, measured_speed, *goal], dtype=float)
        turn_valid = self.reward_mode not in ("turn","combined") or (heading is not None and desired is not None and np.isfinite([heading,desired]).all())
        if not safe or not np.isfinite(data).all() or not turn_valid:
            self.clear()
            return dict(active=False, reason='unsafe_or_invalid', scale=1., updates=self.updates, **self.diagnostics())
        reward = 0.
        reward_parts = None
        key = tuple(goal)
        if self.previous is not None:
            t, d, old_goal = self.previous
            dt = now - t
            if key != old_goal or not 0 < dt <= .25:
                self.clear()
            elif self.pending is not None:
                if self.reward_mode=="legacy":
                    progress = np.clip((d - distance) / dt / .18, -1., 1.)
                    reward = float(np.clip(progress - (.1 if measured_speed < .01 else 0.), -1., 1.))
                    modulation = float(np.clip(reward - self.memory, -1., 1.))
                    memory_reward=reward
                else:
                    from reward_ablation import components
                    reward_parts=components(d,distance,dt,self.v_max,self.w_max,self.previous_turn,heading)
                    pm=.5*float(np.clip(reward_parts['progress']-self.memory,-1,1))
                    tr=reward_parts['turn']
                    reward_parts['progress_modulation']=pm
                    reward_parts['progress_baseline_before']=self.memory
                    reward_parts['turn_modulation']=.5*tr
                    if self.reward_mode=='progress':reward=.5*reward_parts['progress'];modulation=pm
                    elif self.reward_mode=='turn':reward=.5*tr;modulation=.5*tr
                    else:reward=.5*(reward_parts['progress']+tr);modulation=pm+.5*tr
                    # Turn reduction is already signed around zero; no lagged turn baseline.
                    memory_reward=reward_parts['progress'] if self.reward_mode!='turn' else 0.
                if getattr(self, "record_events", False):
                    self.credit_event = dict(now=float(now), dt=float(dt), reward=reward,
                        memory_before=float(self.memory), modulation=modulation,
                        segment=getattr(self, "segment_id", 0), pending=self.pending.copy())
                    if reward_parts is not None:self.credit_event.update(reward_mode=self.reward_mode,components=reward_parts.copy())
                self.memory = np.exp(-dt / 2.) * self.memory + (1 - np.exp(-dt / 2.)) * memory_reward
                old = self.net.W[self.pre, self.post]
                delta = np.clip(.001 * modulation * self.pending, -.001, .001) * self.base
                if self.weight_learning:
                    new = np.clip(old + delta, .95 * self.base, 1.05 * self.base)
                    self.changed_steps += int(np.any(new != old))
                    self.net.W[self.pre, self.post] = new
                    if hasattr(self.net, '_csr'):
                        from scipy.sparse import csr_matrix
                        self.net._csr = csr_matrix(self.net.W.T)
                self.values[self.action] += .1 * (reward - self.values[self.action])
                self.visits[self.action] += 1
                self.updates += 1
        # Deterministic exploration, all choices only reduce forward speed.
        unseen = np.flatnonzero(self.visits == 0)
        self.action = int(unseen[0] if len(unseen) else np.argmax(self.values))
        self.previous_turn = (float(heading),float(desired)) if heading is not None and desired is not None and np.isfinite([heading,desired]).all() else None
        self.previous = (now, distance, key)
        self.pending = self.eligibility.copy()
        return dict(active=True, reward=reward, memory=self.memory, reward_mode=self.reward_mode, reward_components=reward_parts,
                    action=self.action, scale=float(self.scales[self.action]) if self.speed_selection else 1.,
                    updates=self.updates, **self.diagnostics())
