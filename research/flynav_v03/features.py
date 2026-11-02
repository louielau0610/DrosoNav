"""Image-only features; unchanged historical LK and local support definitions."""
import json
from pathlib import Path
import numpy as np
from research.flynav_v01.data import load_lc4
from research.flynav_v01.vision import VisualEncoder
from research.flynav_v01.projection import ColumnProjector
from research.flynav_v01.lplc2_v02 import LocalOpponent, direction_channels, coarse_channels

ROOT = Path(__file__).resolve().parents[2]


def assets():
    video = json.loads((ROOT/'research/flynav_v01/video_config.json').read_text())
    local = json.loads((ROOT/'research/flynav_v01/v02_config.json').read_text())
    return load_lc4(ROOT/video['source_root']), video, local


class Frontend:
    """Causal single camera. No world object, label, or paired-video arguments."""
    def __init__(self):
        self.data, self.video, cfg = assets()
        self.encoder = VisualEncoder(self.video['image_shape'], **self.video['encoder'])
        self.projector = ColumnProjector(self.data, self.video['image_shape'], 12)
        self.local = LocalOpponent(self.video['image_shape'], self.video['radial'], cfg)
        rng = np.random.default_rng(303)
        self.scrambled = {s:d.kernel[:,rng.permutation(d.kernel.shape[1])] for s,d in self.data.items()}

    def reset(self):
        self.encoder.reset()
        self.local.reset()

    def step(self, image, dt, mask=None):
        enc = self.encoder.step(image, dt, mask)
        if not enc['ready']:
            return None
        flow, valid = enc['flow'], enc['flow_valid']
        clean = direction_channels(np.where(valid[..., None], flow, 0.))
        known = np.repeat(valid[..., None], 4, axis=-1).ravel().astype(float)
        exc = self.local.pool(self.local.exc, clean.ravel(), known)
        inh = self.local.pool(self.local.inh, clean.ravel(), known)
        permuted=clean[...,[2,3,0,1]].ravel()
        exc_scrambled=self.local.pool(self.local.exc,permuted,known)
        inh_scrambled=self.local.pool(self.local.inh,permuted,known)
        l2, support = self.local.step_selected('L2', flow, valid, dt)
        l0 = support['opponent']
        z, cells, coverage, scrambled_cells = [], [], [], []
        lc4 = []
        for side in ('L', 'R'):
            p = self.projector.project(enc['expansion'], enc['expansion_valid'], side)
            col = np.nan_to_num(p['values'])
            cell = self.data[side].kernel @ col
            z.extend(col); cells.extend(cell)
            scrambled_cells.extend(self.scrambled[side] @ col)
            coverage.extend(p['coverage'])
            lc4.extend(cell @ self.data[side].bio)
        grid_valid = np.array([valid[y*32:(y+1)*32, x*32:(x+1)*32].mean()
                               for y in range(4) for x in range(4)])
        # 8x8 luminance is a common extra policy input, absent from risk fitting.
        appearance = image.reshape(8, 16, 8, 16).mean(axis=(1, 3)).ravel()
        return {k: np.asarray(v, dtype=np.float32) for k, v in dict(
            z=z, cells=cells, scrambled_cells=scrambled_cells, exc=np.nan_to_num(exc), inh=np.nan_to_num(inh),
            exc_scrambled=np.nan_to_num(exc_scrambled),inh_scrambled=np.nan_to_num(inh_scrambled),
            local_valid=np.isfinite(exc)&np.isfinite(inh), q=coarse_channels(flow, valid),
            valid=grid_valid, image=appearance, l2=np.nan_to_num(l2),
            l0=np.nan_to_num(l0), lc4=lc4, column_coverage=coverage).items()}


def stack_records(records):
    return {key: np.stack([r[key] for r in records]) for key in records[0]}
