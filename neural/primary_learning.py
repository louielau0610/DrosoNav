"""Explicit reward controls for the primary-turn research mode only."""
import numpy as np
from online_learning import OnlineLearning


class PrimaryControlledLearning(OnlineLearning):
    def __init__(self, *args, control='normal', seed=0):
        super().__init__(*args)
        if control not in ('normal', 'zero', 'reverse', 'matched_random'):
            raise ValueError('Unknown primary learning control')
        if self.speed_selection:
            raise ValueError('Primary experiment fixes speed selection off')
        self.control = control
        self.rng = np.random.default_rng(seed)
        self.record_events = True

    def feedback(self, *args, **kwargs):
        if self.control == 'normal':
            return super().feedback(*args, **kwargs)
        learning = self.weight_learning
        self.weight_learning = False
        try:
            result = super().feedback(*args, **kwargs)
        finally:
            self.weight_learning = learning
        event = getattr(self, 'credit_event', None)
        if learning and event is not None:
            old = self.net.W[self.pre, self.post].copy()
            delta = np.clip(.001 * event['modulation'] * event['pending'], -.001, .001) * self.base
            if self.control == 'zero':
                delta.fill(0.)
            elif self.control == 'reverse':
                delta *= -1.
            else:
                magnitude = np.abs(np.clip(old+delta, .95*self.base, 1.05*self.base)-old)
                delta = magnitude * self.rng.choice([-1., 1.], len(old))
                bad = (old+delta < .95*self.base) | (old+delta > 1.05*self.base)
                delta[bad] *= -1.
                assert np.allclose(abs(delta), magnitude, atol=1e-15, rtol=0)
            new = np.clip(old+delta, .95*self.base, 1.05*self.base)
            self.changed_steps += int(np.any(new != old))
            self.net.W[self.pre, self.post] = new
            if hasattr(self.net, '_csr'):
                from scipy.sparse import csr_matrix
                self.net._csr = csr_matrix(self.net.W.T)
            result.update(self.diagnostics())
        result['primary_learning_control'] = self.control
        return result
