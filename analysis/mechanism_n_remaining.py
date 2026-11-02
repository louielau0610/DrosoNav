"""Save the single missing N M0 task after its retained clock/odom failure."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'profiles/experiments/nav_mechanism_v1/N.json'
manifest=json.loads(source.read_text())
manifest['batch_id']='nav_mechanism_v1_N_M0_Q2_remaining'
manifest['continuation_of']='results/nav_mechanism_v1/N_20261026'
manifest['trials']=[r for r in manifest['trials'] if r['task_id']=='M0_Q2_normal']
manifest['tasks']=[r for r in manifest['tasks'] if r['task_id']=='M0_Q2_normal']
(source.parent/'N_remaining.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Saved N M0_Q2 only; M3 remains conditional on M0.')
