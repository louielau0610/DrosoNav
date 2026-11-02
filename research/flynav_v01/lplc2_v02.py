"""Local motion opponency abstractions, not measured MaleCNS LPLC2 synapses."""
import numpy as np
from scipy import sparse

from research.flynav_v01.network import RadialOpponent


def direction_channels(flow):
    """Right, left, down, up half-wave channels, in pixels/second."""
    f = np.asarray(flow)
    return np.stack([np.maximum(f[..., 0], 0), np.maximum(-f[..., 0], 0),
                     np.maximum(f[..., 1], 0), np.maximum(-f[..., 1], 0)], axis=-1)


class LocalOpponent:
    def __init__(self, image_shape, radial, config):
        self.shape, self.config = tuple(image_shape), config
        self.l0 = RadialOpponent(image_shape, **radial)
        self.centers = np.asarray(radial['centers_xy'])
        h, w = self.shape
        yy, xx = np.mgrid[:h, :w]
        ex_rows, ex_cols, in_rows, in_cols = [], [], [], []
        radial_rows, radial_cols = [], []
        self.region_sizes = []
        for c, (cx, cy) in enumerate(self.centers):
            dx, dy = xx - cx, yy - cy
            radius = np.hypot(dx, dy)
            # Arm identity retains spatial position independently of flow direction.
            arm = np.where(np.abs(dx) >= np.abs(dy), np.where(dx >= 0, 0, 1), np.where(dy >= 0, 2, 3))
            for a in range(4):
                for ring in range(2):
                    j = c * 8 + a * 2 + ring
                    inner = radial['inner_radius'] if ring == 0 else 7.5
                    outer = 7.5 if ring == 0 else radial['outer_radius']
                    exc = (arm == a) & (radius >= inner) & (radius < outer)
                    # Wider same-arm field abstracts a direction-selective surround.
                    inh = (arm == a) & (radius >= max(1, inner - 3)) & (radius < config['inhibitory_outer_radius'])
                    pixels, surround = np.flatnonzero(exc), np.flatnonzero(inh)
                    ex_rows.extend([j] * len(pixels)); ex_cols.extend((pixels * 4 + a).tolist())
                    in_rows.extend([j] * len(surround)); in_cols.extend((surround * 4 + (a ^ 1)).tolist())
                    radial_rows.extend([j] * len(pixels)); radial_cols.extend((c * h * w + pixels).tolist())
                    self.region_sizes.append(len(pixels))
        size = len(self.centers) * 8
        self.exc = sparse.csr_matrix((np.ones(len(ex_rows)), (ex_rows, ex_cols)), shape=(size, h*w*4))
        self.inh = sparse.csr_matrix((np.ones(len(in_rows)), (in_rows, in_cols)), shape=(size, h*w*4))
        self.radial_pool = sparse.csr_matrix((np.ones(len(radial_rows)), (radial_rows, radial_cols)),
                                            shape=(size, len(self.centers)*h*w))
        self.region_sizes = np.asarray(self.region_sizes).reshape(-1, 4, 2)
        self.reset()

    def reset(self):
        self.states = {}

    @staticmethod
    def pool(matrix, signal, valid):
        count = matrix @ valid
        return np.divide(matrix @ signal, count, out=np.full(len(count), np.nan), where=count > 0)

    def filter(self, name, score, dt):
        previous = self.states.get(name, np.zeros_like(score))
        alpha = -np.expm1(-dt / self.config['time_constant_seconds'])
        state = np.where(np.isfinite(score), previous + alpha * (score - previous), previous)
        self.states[name] = state
        return np.where(np.isfinite(score), state, np.nan)

    def branch_score(self, exc, inh, mode):
        lam = 0. if mode == 'no_inhibition' else self.config['lambda_inhibition']
        signed = (exc - lam * inh) / (self.config['normalization_speed_px_s'] + exc + lam * inh)
        if mode == 'global_rect':
            branches = np.mean(signed, axis=-1)
            interaction = (branches[:,0]*branches[:,1]+branches[:,2]*branches[:,3])/2
            return np.maximum(branches.mean(axis=1)+self.config['branch_gain']*interaction,0)
        raw = np.maximum(signed, 0)
        branches = np.mean(raw, axis=-1)
        if mode == 'no_branches':
            branches = np.repeat(branches.mean(axis=1, keepdims=True), 4, axis=1)
        interaction = (branches[:, 0] * branches[:, 1] + branches[:, 2] * branches[:, 3]) / 2
        return branches.mean(axis=1) + self.config['branch_gain'] * interaction

    def step(self, flow, valid, dt):
        clean = np.where(valid[..., None], flow, 0.)
        channels = direction_channels(clean)
        channel_valid = np.repeat(valid[..., None], 4, axis=-1).ravel().astype(float)
        exc = self.pool(self.exc, channels.ravel(), channel_valid).reshape(-1, 4, 2)
        inh = self.pool(self.inh, channels.ravel(), channel_valid).reshape(-1, 4, 2)
        radial_flow = np.einsum('mhwc,hwc->mhw', self.l0.radial, clean)
        radial_valid = np.broadcast_to(valid, radial_flow.shape).ravel().astype(float)
        outward = self.pool(self.radial_pool, np.maximum(radial_flow, 0).ravel(), radial_valid).reshape(-1, 4, 2)
        inward = self.pool(self.radial_pool, np.maximum(-radial_flow, 0).ravel(), radial_valid).reshape(-1, 4, 2)
        l1 = np.mean(np.maximum(outward - self.config['lambda_inhibition'] * inward, 0), axis=(1, 2))
        original = self.l0.forward(flow, valid)
        results = {'L0': original['opponent'], 'L1': l1}
        for mode, name in [('normal', 'L2'), ('no_inhibition', 'L2-no-inhibition'),
                           ('global_rect', 'L2-global-rect'), ('no_branches', 'L2-no-branches')]:
            results[name] = self.branch_score(exc, inh, mode)
        permuted = channels[..., self.config['direction_permutation']]
        pe = self.pool(self.exc, permuted.ravel(), channel_valid).reshape(-1, 4, 2)
        pi = self.pool(self.inh, permuted.ravel(), channel_valid).reshape(-1, 4, 2)
        results['L2-permuted'] = self.branch_score(pe, pi, 'normal')
        results['L2-no-time'] = results['L2'].copy()
        for name in ['L2', 'L2-no-inhibition', 'L2-global-rect', 'L2-no-branches', 'L2-permuted']:
            results[name] = self.filter(name, results[name], dt)
        results['L0-time'] = self.filter('L0-time', results['L0'], dt)
        results['L1-time'] = self.filter('L1-time', results['L1'], dt)
        return results, original

    def step_selected(self, name, flow, valid, dt):
        """Independent replay of one main mechanism, without computing ablations."""
        support=self.l0.forward(flow,valid)
        if name=='L0': return support['opponent'],support
        clean=np.where(valid[...,None],flow,0.)
        if name=='L1':
            radial=np.einsum('mhwc,hwc->mhw',self.l0.radial,clean)
            known=np.broadcast_to(valid,radial.shape).ravel().astype(float)
            e=self.pool(self.radial_pool,np.maximum(radial,0).ravel(),known).reshape(-1,4,2)
            i=self.pool(self.radial_pool,np.maximum(-radial,0).ravel(),known).reshape(-1,4,2)
            return np.maximum(e-self.config['lambda_inhibition']*i,0).mean(axis=(1,2)),support
        channels=direction_channels(clean).ravel()
        known=np.repeat(valid[...,None],4,axis=-1).ravel().astype(float)
        e=self.pool(self.exc,channels,known).reshape(-1,4,2)
        i=self.pool(self.inh,channels,known).reshape(-1,4,2)
        mode='global_rect' if name=='L2-global-rect' else 'normal'
        return self.filter(name,self.branch_score(e,i,mode),dt),support


def coarse_channels(flow, valid):
    """Observed 4x4 grid of four direction channels; 64 learned-filter inputs."""
    channels = direction_channels(np.where(valid[..., None], flow, 0.))
    h, w = valid.shape
    values = []
    for y in range(4):
        for x in range(4):
            sl = np.s_[y*h//4:(y+1)*h//4, x*w//4:(x+1)*w//4]
            mask = valid[sl]
            values.extend(channels[sl][mask].mean(axis=0) if mask.any() else [np.nan] * 4)
    return np.array(values)


def geometric_ttc(flow, valid, centers, radius=12):
    """Local isotropic affine flow F=a*p+b; tau=1/a, no object/depth oracle."""
    h, w = valid.shape
    yy, xx = np.mgrid[:h, :w]
    rates = []
    for cx, cy in centers:
        mask = valid & ((xx-cx)**2 + (yy-cy)**2 <= radius**2)
        if mask.sum() < 6:
            continue
        p = np.column_stack([xx[mask], yy[mask]]).astype(float)
        f = flow[mask]
        p -= p.mean(axis=0)
        f = f - f.mean(axis=0)
        rates.append(max(0., float(np.sum(p*f) / np.sum(p*p))))
    return float(max(rates)) if rates else np.nan


def ttc_bank(flow, valid, centers):
    return np.array([geometric_ttc(flow, valid, [center]) for center in centers])
