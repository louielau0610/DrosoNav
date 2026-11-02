"""Fixed LC4 structural readout and an engineered LPLC2-inspired template bank.

Inputs are explicit column signals and flow, not images or simulator truth.
The core has no learned policy, membrane dynamics or biological LPLC2 weights.
"""
import numpy as np


def lc4_readout(data, column_signal, variant='BIO'):
    """Return LC4 activity and two features per side; no fitting or calibration."""
    z = np.asarray(column_signal, dtype=float)
    if z.shape != data.column_q.shape or not np.isfinite(z).all() or np.any(z < 0):
        raise ValueError('Column signal must be finite, nonnegative and in the frozen column order.')
    x = data.kernel @ z
    if variant == 'BIO':
        features = x @ data.bio
        names = [f'dnp02_{data.side}', f'dnp11_{data.side}']
    elif variant == 'SMOOTH':
        features = x @ data.smooth
        names = [f'smooth02_{data.side}', f'smooth11_{data.side}']
    elif variant == 'CONSTANT':
        features = np.repeat(x.mean(), 2)
        names = [f'uniform02_{data.side}', f'uniform11_{data.side}']
    elif variant == 'MOMENT':
        # Preserve both magnitude and the historical normalized spatial moment.
        total = x.sum()
        center = np.dot(x, data.cell_q) / total if total > 0 else 0.
        features = np.array([x.mean(), center])
        names = [f'mean_activity_{data.side}', f'moment_{data.side}']
    else:
        raise ValueError(f'Unknown LC4 variant: {variant}')
    return dict(activity=x, features=features, names=names)


class RadialOpponent:
    """Local radial E_out - gain * E_in, followed by ReLU.

    Coordinates are image pixels (x right, y down); flow is pixels/second.
    Centers/radii/gain are explicit engineering inputs, not neural measurements.
    """
    def __init__(self, image_shape, centers_xy, inner_radius, outer_radius, inhibition_gain):
        self.image_shape = tuple(image_shape)
        self.centers = np.asarray(centers_xy, dtype=float)
        if len(self.image_shape) != 2 or min(self.image_shape) <= 0:
            raise ValueError('Expected a positive (height, width).')
        if self.centers.ndim != 2 or self.centers.shape[1] != 2 or len(self.centers) == 0:
            raise ValueError('Expected at least one (x, y) center.')
        if not np.isfinite(self.centers).all() or not np.isfinite([inner_radius, outer_radius, inhibition_gain]).all():
            raise ValueError('Template parameters must be finite.')
        if not 0 <= inner_radius < outer_radius or inhibition_gain < 0:
            raise ValueError('Expected 0 <= inner < outer and nonnegative inhibition.')
        self.inhibition_gain = inhibition_gain
        yy, xx = np.mgrid[:self.image_shape[0], :self.image_shape[1]]
        displacement = np.stack([xx, yy], axis=-1)[None] - self.centers[:, None, None, :]
        radius = np.linalg.norm(displacement, axis=-1)
        self.radial = np.divide(displacement, radius[..., None], out=np.zeros_like(displacement),
                                where=radius[..., None] > 0)
        self.support = (radius >= inner_radius) & (radius <= outer_radius) & (radius > 0)
        self.counts = self.support.sum(axis=(1, 2))
        if np.any(self.counts == 0):
            raise ValueError('Every template needs sampled pixels inside the image.')
        h, w = self.image_shape
        cx, cy = self.centers.T
        self.aperture_in_frame = ((cx - outer_radius >= 0) & (cx + outer_radius <= w - 1)
                                  & (cy - outer_radius >= 0) & (cy + outer_radius <= h - 1))

    def forward(self, flow, valid_mask=None):
        """Keep empty support unknown (NaN); report incomplete spatial coverage."""
        flow = np.asarray(flow, dtype=float)
        if flow.shape != (*self.image_shape, 2):
            raise ValueError('Flow must have shape (height, width, 2).')
        valid_mask = np.ones(self.image_shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != self.image_shape or not np.isfinite(flow[valid_mask]).all():
            raise ValueError('Flow validity mask must match and valid flow values must be finite.')
        clean_flow = np.where(valid_mask[..., None], flow, 0.)
        radial_flow = np.einsum('mhwc,hwc->mhw', self.radial, clean_flow)
        support = self.support & valid_mask[None]
        count = support.sum(axis=(1, 2))
        outward = np.divide((np.maximum(radial_flow, 0.) * support).sum(axis=(1, 2)), count,
                            out=np.full(len(count), np.nan), where=count > 0)
        inward = np.divide((np.maximum(-radial_flow, 0.) * support).sum(axis=(1, 2)), count,
                           out=np.full(len(count), np.nan), where=count > 0)
        return dict(outward=outward, inward=inward,
                    opponent=np.maximum(outward - self.inhibition_gain * inward, 0.),
                    valid=count > 0, support_fraction=count / self.counts,
                    complete_support=self.aperture_in_frame & (count == self.counts))


class DualPathNetwork:
    """Concatenated fixed features; ablations do not change the surviving branch."""
    def __init__(self, lc4_data, radial_bank):
        self.lc4_data = lc4_data
        self.radial_bank = radial_bank

    def forward(self, columns, flow, valid_mask=None, variant='BIO', ablation='both'):
        if ablation not in ('both', 'lc4_only', 'lplc2_only'):
            raise ValueError(f'Unknown ablation: {ablation}')
        lc4 = {side: lc4_readout(self.lc4_data[side], columns[side], variant) for side in ('L', 'R')}
        lplc2 = self.radial_bank.forward(flow, valid_mask)
        features = np.concatenate([lc4['L']['features'], lc4['R']['features'], lplc2['opponent']])
        valid = np.concatenate([np.ones(4, dtype=bool), lplc2['valid']])
        names = lc4['L']['names'] + lc4['R']['names'] + [f'radial_{i}' for i in range(len(lplc2['opponent']))]
        active = np.ones(len(features), dtype=bool)
        if ablation == 'lc4_only':
            active[4:] = False
        if ablation == 'lplc2_only':
            active[:4] = False
        features[~active] = 0.
        return dict(features=features, valid=valid, active_mask=active, feature_names=names,
                    lc4=lc4, lplc2=lplc2, variant=variant, ablation=ablation)
