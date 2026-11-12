"""Shared result serialization and physical-metric Pareto selection."""
import json
import numpy as np


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def nondominated(values):
    """Minimize each physical metric separately; no weighted scalar score."""
    values=np.asarray(values)
    return [i for i,value in enumerate(values)
            if not any(np.all(other<=value) and np.any(other<value) for other in values)]
