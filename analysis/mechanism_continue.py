"""Save only missing C tasks after the retained startup failure; no automatic retry."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'profiles/experiments/nav_mechanism_v1/C.json'
manifest=json.loads(source.read_text())
rows=json.loads((ROOT/'results/nav_mechanism_v1/C_20261026/summary.json').read_text())
done={r['task_id'] for r in rows if r['trial_valid']}
manifest['batch_id']+=' Remaining'
manifest['continuation_of']='results/nav_mechanism_v1/C_20261026'
manifest['trials']=[r for r in manifest['trials'] if r['task_id'] not in done]
manifest['tasks']=[r for r in manifest['tasks'] if r['task_id'] not in done]
(source.parent/'C_remaining.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Saved missing C tasks:',[r['task_id'] for r in manifest['trials']])
