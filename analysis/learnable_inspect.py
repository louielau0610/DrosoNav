"""Read local numerical prerequisites without modifying historical artifacts."""
from pathlib import Path
import importlib.util
import numpy as np

root = Path(__file__).resolve().parents[1]
path = root / 'results/malecns_history_v1/capacity_v1_20261027_01/graph_O.npz'
with np.load(path) as d:
    print('saved_graph', [(k, d[k].shape, str(d[k].dtype)) for k in d.files])
    print('signs', np.unique(d['sign'], return_counts=True))
print('packages', {m: bool(importlib.util.find_spec(m)) for m in ['torch', 'numpy', 'scipy', 'matplotlib', 'pandas']})
if importlib.util.find_spec('torch'):
    import torch
    print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('device', torch.cuda.get_device_name(0))
