"""Opt-in fitted primary steering, consuming actual neural state only.

The encoder and supervised target are engineering assumptions. No analytic
heading/goal term is supplied to this readout at inference time.
"""
import hashlib
import numpy as np


class RawLinearReadout:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as d:
            self.theta = d['theta'].copy()
        if self.theta.shape != (5,) or not np.isfinite(self.theta).all():
            raise ValueError('Invalid raw-input linear baseline')

    def predict(self, heading, goal):
        x = np.array([np.sin(heading), np.cos(heading), np.sin(goal), np.cos(goal), 1.])
        return float(np.clip(x @ self.theta, -1., 1.))


class PrimaryReadout:
    def __init__(self, path, conn):
        with np.load(path, allow_pickle=False) as d:
            self.recurrence_mode = str(d['recurrence_mode'].item()) if 'recurrence_mode' in d else 'full'
            self.indices = d['indices'].copy()
            self.mean = d['mean'].copy()
            self.scale = d['scale'].copy()
            self.theta = d['theta'].copy()
            expected = str(d['matrix_sha256'].item())
            self.kernel_train = d['kernel_train'].copy() if 'kernel_train' in d else None
            self.kernel_alpha = d['kernel_alpha'].copy() if 'kernel_alpha' in d else None
            self.kernel_degree = int(d['kernel_degree']) if 'kernel_degree' in d else 2
            self.kernel_gamma = float(d['kernel_gamma']) if 'kernel_gamma' in d else 0.
            self.feature_mode = str(d['feature_mode'].item()) if 'feature_mode' in d else 'rates'
            self.observer_tau = float(d['voltage_observer_tau']) if 'voltage_observer_tau' in d else (.2 if self.feature_mode=='state_ema' else .05)
            self.pool_matrix = d['pool_matrix'].copy() if 'pool_matrix' in d else None
        actual = hashlib.sha256(conn.syn.tobytes()).hexdigest()
        if expected != actual:
            raise ValueError('Primary readout does not match selected connectivity')
        count = len(self.indices) * (3 if self.feature_mode == 'state_ema' else 2 if self.feature_mode in ('rates_voltage', 'rates_voltage_ema') else 1)
        if self.pool_matrix is not None:
            if self.pool_matrix.ndim != 2 or self.pool_matrix.shape[0] != count or not np.isfinite(self.pool_matrix).all():
                raise ValueError('Invalid neural pooling matrix')
            count = self.pool_matrix.shape[1]
        if (self.feature_mode not in ('rates', 'rates_voltage', 'rates_voltage_ema', 'state_ema')
                or self.indices.ndim != 1 or len(set(self.indices)) != len(self.indices)
                or np.any(self.indices < 0) or np.any(self.indices >= conn.n)
                or self.mean.shape != (count,)
                or self.scale.shape != (count,)
                or self.theta.shape != (count + 1,)
                or not all(np.isfinite(x).all() for x in (self.mean, self.scale, self.theta))
                or np.any(self.scale <= 0)):
            raise ValueError('Invalid primary readout artifact')
        if self.kernel_train is not None and (
                self.kernel_train.ndim != 2 or self.kernel_train.shape[1] != count
                or self.kernel_alpha.shape != (len(self.kernel_train),)
                or not np.isfinite(self.kernel_train).all() or not np.isfinite(self.kernel_alpha).all()):
            raise ValueError('Invalid kernel readout artifact')
        if self.kernel_degree not in (0, 2, 3, 4) or not np.isfinite(self.kernel_gamma) or self.kernel_gamma < 0:
            raise ValueError('Invalid kernel parameters')

    def predict(self, rates, voltage=None, synaptic=None, adaptation=None, bounded=True):
        x = np.asarray(rates)[self.indices]
        if not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError('Nonfinite/negative neural activity')
        if self.feature_mode == 'state_ema':
            if any(a is None for a in (voltage, synaptic, adaptation)):
                raise ValueError('State readout requires actual passive voltage, current and adaptation')
            v, current, adapt = [np.asarray(a)[self.indices] for a in (voltage, synaptic, adaptation)]
            if not all(np.isfinite(a).all() for a in (v,current,adapt)):
                raise ValueError('Nonfinite neural state')
            silent = (np.max(x,initial=0.) < 1e-6 and np.max(abs(v+52.),initial=0.) < 1e-3
                      and np.max(abs(current),initial=0.) < 1e-6 and np.max(abs(adapt),initial=0.) < 1e-6)
            x = np.r_[v,current,adapt]
        elif self.feature_mode in ('rates_voltage', 'rates_voltage_ema'):
            if voltage is None:
                raise ValueError('Membrane readout requires actual voltage')
            v = np.asarray(voltage)[self.indices]
            if not np.isfinite(v).all():
                raise ValueError('Nonfinite membrane activity')
            silent = np.max(x, initial=0.) < 1e-6 and np.max(np.abs(v + 52.), initial=0.) < 1e-6
            x = np.r_[x, v]
        else:
            silent = np.max(x, initial=0.) < 1e-6
        # No neural activity must not create a turn from a fitted intercept.
        if silent:
            return 0.0
        if self.pool_matrix is not None:
            x = x @ self.pool_matrix
        z = (x-self.mean)/self.scale
        if self.kernel_train is None:
            value = np.r_[z, 1.] @ self.theta
        elif self.kernel_degree:
            value = (1 + self.kernel_train @ z / len(z))**self.kernel_degree @ self.kernel_alpha
        else:
            distances = np.maximum(0., (self.kernel_train**2).sum(1) + z@z - 2*self.kernel_train@z)
            value = np.exp(-self.kernel_gamma*distances/len(z)) @ self.kernel_alpha
        if not np.isfinite(value):
            raise ValueError('Nonfinite primary prediction')
        return float(np.clip(value, -1., 1.) if bounded else value)
