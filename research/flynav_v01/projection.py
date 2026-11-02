"""Explicit one-dimensional engineering surrogate; not calibrated fly vision."""
import numpy as np


class ColumnProjector:
    def __init__(self, lc4_data, image_shape, margin):
        self.shape = tuple(image_shape)
        h, w = self.shape
        if margin < 0 or margin * 2 >= min(h, w) - 1:
            raise ValueError('Projection margin leaves no usable image region.')
        self.margin = margin
        middle = (w - 1) / 2
        self.column_x = {}
        for side, sign in (('L', -1), ('R', 1)):
            q = lc4_data[side].column_q
            if not np.isfinite(q).all() or np.any(np.abs(q) > 1 + 1e-12):
                raise ValueError('This explicit surrogate requires the frozen q range [-1,1].')
            self.column_x[side] = middle + sign * (q + 1) / 2 * (middle - margin)

    def project(self, expansion, valid_mask, side):
        """Vertical mean plus horizontal linear interpolation; retain coverage."""
        expansion = np.asarray(expansion, dtype=float)
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if expansion.shape != self.shape or valid_mask.shape != self.shape:
            raise ValueError('Expansion map and validity must match the projection image.')
        if not np.isfinite(expansion[valid_mask]).all() or np.any(expansion[valid_mask] < 0):
            raise ValueError('Known expansion values must be finite and nonnegative.')
        rows = slice(self.margin, self.shape[0] - self.margin)
        known = valid_mask[rows]
        numerator = np.where(known, expansion[rows], 0.).mean(axis=0)
        coverage = known.mean(axis=0)
        x = self.column_x[side]
        low = np.floor(x).astype(int)
        high = np.minimum(low + 1, self.shape[1] - 1)
        fraction = x - low
        mass = (1 - fraction) * coverage[low] + fraction * coverage[high]
        value = (1 - fraction) * numerator[low] + fraction * numerator[high]
        values = np.divide(value, mass, out=np.full(len(x), np.nan), where=mass > 0)
        return dict(values=values, valid=mass > 0, coverage=mass,
                    complete_support=np.isclose(mass, 1., rtol=0, atol=1e-12),
                    mapping_kind='engineering_surrogate_bilateral_q_stripes')
