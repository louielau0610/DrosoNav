"""Small-displacement image-only Lucas-Kanade flow and expansion-rate proxy."""
import numpy as np
from scipy.ndimage import binary_erosion, uniform_filter


class VisualEncoder:
    def __init__(self, image_shape, window, min_eigenvalue, max_residual, max_displacement):
        self.shape = tuple(image_shape)
        if window < 3 or window % 2 != 1 or min(min_eigenvalue, max_residual, max_displacement) <= 0:
            raise ValueError('Use an odd window >=3 and positive quality thresholds.')
        self.window = window
        self.min_eigenvalue = min_eigenvalue
        self.max_residual = max_residual
        self.max_displacement = max_displacement
        self.reset()

    def reset(self):
        self.previous = None
        self.previous_mask = None

    def step(self, frame, dt, valid_mask=None):
        """Causal two-frame estimate; first frame warms up, no fabricated zero flow."""
        frame = np.asarray(frame, dtype=float)
        if frame.shape != self.shape or not np.isfinite(frame).all() or np.any((frame < 0) | (frame > 1)):
            raise ValueError('Expected finite normalized grayscale with the configured shape.')
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('dt must be positive seconds between frames.')
        mask = np.ones(self.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
        if mask.shape != self.shape:
            raise ValueError('Pixel validity mask must match the image.')
        if self.previous is None:
            self.previous, self.previous_mask = frame.copy(), mask.copy()
            return dict(ready=False)
        previous, previous_mask = self.previous, self.previous_mask
        self.previous, self.previous_mask = frame.copy(), mask.copy()
        pair_mask = previous_mask & mask
        average = (previous + frame) / 2
        iy, ix = np.gradient(average)
        it = frame - previous
        mean = lambda value: uniform_filter(value, size=self.window, mode='constant')
        a, b, c = mean(ix * ix), mean(ix * iy), mean(iy * iy)
        d, e = mean(ix * it), mean(iy * it)
        eigen_min = .5 * (a + c - np.sqrt((a - c) ** 2 + 4 * b * b))
        determinant = a * c - b * b
        textured = (eigen_min >= self.min_eigenvalue) & (determinant > 0)
        u = np.divide(b * e - c * d, determinant, out=np.zeros(self.shape), where=textured)
        v = np.divide(b * d - a * e, determinant, out=np.zeros(self.shape), where=textured)
        # Local least-squares brightness residual in normalized intensity units.
        residual = np.sqrt(np.maximum(a*u*u + 2*b*u*v + c*v*v + 2*d*u + 2*e*v + mean(it*it), 0))
        spatial_support = binary_erosion(pair_mask, structure=np.ones((self.window + 2, self.window + 2)),
                                         border_value=0)
        valid = (textured & spatial_support & (residual <= self.max_residual)
                 & (np.hypot(u, v) <= self.max_displacement))
        flow = np.stack([u, v], axis=-1) / dt
        # Only central derivatives whose full 3x3 neighborhood is known are used.
        expansion_valid = binary_erosion(valid, structure=np.ones((3, 3)), border_value=0)
        signed_expansion = .5 * (np.gradient(flow[..., 0], axis=1) + np.gradient(flow[..., 1], axis=0))
        expansion = np.where(expansion_valid, np.maximum(signed_expansion, 0), np.nan)
        contrast = np.where(pair_mask, it / dt, np.nan)
        return dict(ready=True, flow=np.where(valid[..., None], flow, np.nan), flow_valid=valid,
                    expansion=expansion, expansion_valid=expansion_valid,
                    temporal_contrast=contrast, on_contrast=np.maximum(contrast, 0),
                    off_contrast=np.maximum(-contrast, 0), min_eigenvalue=eigen_min,
                    brightness_residual=residual, signed_expansion=np.where(expansion_valid, signed_expansion, np.nan))
