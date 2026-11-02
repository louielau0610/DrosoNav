"""Experimental artifacts require source binding and a declared preflight gate."""
from pathlib import Path
import json
from .models import ROOT,digest

def load_experimental(path,minimum_direction=.9):
    artifact=Path(path);base=artifact.parent;protocol=json.loads((base/'protocol.json').read_text());manifest=json.loads((base/'manifest.json').read_text());summary=json.loads((base/'summary.json').read_text())
    dependencies=['fusion/structure.py','neural/connectome_net.py','neural/circuit_io.py','neural/rate_net.py','neural/network_factory.py','connectome/malecns_subgraph.json','connectome/malecns_centroids.json']
    for name in dependencies:
        if name not in manifest or digest(ROOT/name)!=manifest[name]:raise ValueError('Experimental feature/graph source binding mismatch: '+name)
    rows=[r for r in summary if r.get('artifact_sha256')==digest(artifact)]
    if len(rows)!=1:raise ValueError('Artifact identity not in completed study')
    if rows[0]['test_direction_fraction']<minimum_direction:raise ValueError('Signal gate failed; artifact is offline research only')
    if protocol.get('train_episodes')!=320 or protocol.get('test_seed')!=41003:raise ValueError('Unknown training protocol')
    from .structure import Reservoir
    return Reservoir.load(artifact)
