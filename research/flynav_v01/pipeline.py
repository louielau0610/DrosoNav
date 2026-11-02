"""One causal image stream supplies both branches, with explicit missingness."""
import numpy as np

from research.flynav_v01.network import DualPathNetwork, RadialOpponent
from research.flynav_v01.projection import ColumnProjector
from research.flynav_v01.vision import VisualEncoder


class VideoDualPath:
    def __init__(self, lc4_data, config):
        self.data = lc4_data
        self.encoder = VisualEncoder(config['image_shape'], **config['encoder'])
        self.projector = ColumnProjector(lc4_data, config['image_shape'], config['projection']['margin'])
        self.bank = RadialOpponent(config['image_shape'], **config['radial'])
        self.network = DualPathNetwork(lc4_data, self.bank)

    def reset(self):
        self.encoder.reset()

    def step(self, frame, dt, valid_mask=None, variant='BIO', ablation='both'):
        encoded = self.encoder.step(frame, dt, valid_mask)
        if not encoded['ready']:
            return dict(ready=False, encoder=encoded)
        projections = {s: self.projector.project(encoded['expansion'], encoded['expansion_valid'], s)
                       for s in ('L', 'R')}
        # Internal finite placeholders permit existing matrix code; every affected
        # output is marked unknown below, never exposed as measured zero activity.
        columns = {s: np.where(p['valid'], p['values'], 0.) for s, p in projections.items()}
        result = self.network.forward(columns, encoded['flow'], encoded['flow_valid'], variant, ablation)
        complete = np.concatenate([np.repeat(projections[s]['complete_support'].all(), 2) for s in ('L', 'R')]
                                  + [result['lplc2']['complete_support']])
        for index, side in enumerate(('L', 'R')):
            missing_cells = self.data[side].kernel @ (~projections[side]['valid']).astype(float) > 0
            result['lc4'][side]['activity'][missing_cells] = np.nan
            if missing_cells.any():
                result['lc4'][side]['features'][:] = np.nan
                indices = np.arange(index * 2, index * 2 + 2)
                result['valid'][indices] = False
                active = indices[result['active_mask'][indices]]
                result['features'][active] = np.nan
        result.update(ready=True, encoder=encoded, projection=projections, complete_support=complete)
        return result
