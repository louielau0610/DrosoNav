"""Read the existing audited LC4 arrays and archived baselines, without fitting."""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class LC4SideData:
    side: str
    body_ids: np.ndarray
    column_ids: np.ndarray
    kernel: np.ndarray
    column_q: np.ndarray
    cell_q: np.ndarray
    raw_weights: np.ndarray
    bio: np.ndarray
    smooth: np.ndarray
    valid_viewing_vector: np.ndarray


def load_lc4(source_root):
    """Load b_01 plus its parent grid metadata, preserving frozen array order."""
    source_root = Path(source_root)
    result = {}
    for side, shape in [('L', (71, 867)), ('R', (55, 875))]:
        with np.load(source_root / 'frozen_A' / f'prepared_{side}.npz', allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        with np.load(source_root / f'model_weights_{side}.npz', allow_pickle=False) as archive:
            saved_ids, saved_bio, smooth = archive['body_ids'], archive['BIO'], archive['SMOOTH']
        with (source_root.parent / f'independent_grid_{side}.csv').open(encoding='utf-8-sig', newline='') as f:
            grid = {(int(row['hex1']), int(row['hex2'])): row['direct_viewing_vector_available'] == 'True'
                    for row in csv.DictReader(f)}
        columns = np.column_stack([arrays['hex1'], arrays['hex2']])
        viewing_valid = np.array([grid[tuple(column)] for column in columns], dtype=bool)
        kernel, raw = arrays['kernel'], arrays['raw_weights']
        if kernel.shape != shape or raw.shape != (shape[0], 2):
            raise ValueError(f'{side}: source dimensions disagree with audited data.')
        if not np.array_equal(saved_ids, arrays['body_ids']):
            raise ValueError(f'{side}: archived baseline body order differs from K.')
        if not np.isfinite(kernel).all() or np.any(kernel < 0) or not np.allclose(kernel.sum(axis=1), 1.):
            raise ValueError(f'{side}: invalid input kernel.')
        if not np.isfinite(raw).all() or np.any(raw < 0) or np.any(raw.sum(axis=0) <= 0):
            raise ValueError(f'{side}: invalid DN counts.')
        bio = raw / raw.sum(axis=0)
        if not np.allclose(bio, saved_bio, rtol=0, atol=1e-12):
            raise ValueError(f'{side}: BIO column normalization differs from archive.')
        if smooth.shape != bio.shape or not np.isfinite(smooth).all() or np.any(smooth < 0):
            raise ValueError(f'{side}: invalid archived SMOOTH weights.')
        if not np.allclose(smooth.sum(axis=0), 1., rtol=0, atol=1e-12):
            raise ValueError(f'{side}: archived SMOOTH columns are not normalized.')
        if not np.allclose(kernel @ arrays['column_q'], arrays['cell_q'], rtol=0, atol=1e-12):
            raise ValueError(f'{side}: frozen q axes do not agree.')
        result[side] = LC4SideData(side, arrays['body_ids'], columns, kernel, arrays['column_q'],
                                   arrays['cell_q'], raw, bio, smooth, viewing_valid)
    return result
