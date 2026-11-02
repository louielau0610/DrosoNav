"""Freeze the one permitted DWA choice after the twelve P0 development trials."""
import argparse
import json
from pathlib import Path
from .dwa import PRESETS, PARAMETERS

def select_dwa(rows):
    if len(rows) != 12 or any(not r.get('trial_valid') or r.get('profile') != 'dwa_local' for r in rows):
        raise ValueError('DWA selection requires all 12 valid development results')
    scores = {}
    common = None
    for preset in PRESETS:
        chosen = [r for r in rows if r['dwa_preset'] == preset]
        tasks = {r['task_id'] for r in chosen}
        if len(chosen) != 4 or len(tasks) != 4 or (common is not None and tasks != common):
            raise ValueError('Each preset must use the same four distinct development tasks')
        common = tasks
        scores[preset] = dict(successes=sum(r['success'] for r in chosen), time_cost=sum(r['time_cost'] for r in chosen))
    winner = min(PRESETS, key=lambda name: (-scores[name]['successes'], scores[name]['time_cost'], name != 'balanced', list(PRESETS).index(name)))
    return dict(preset=winner, weights=list(PRESETS[winner]), parameters=PARAMETERS,
                development_tasks=sorted(common), scores=scores, rule='success count, then all-task time cost, then balanced')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', required=True, help='P0 development output folder')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    folder = Path(args.results)
    protocol = json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    if protocol['manifest']['stage'] != 'p0_dwa':
        raise ValueError('Selection is only defined on P0 DWA development data')
    result = select_dwa(json.loads((folder/'summary.json').read_text(encoding='utf-8')))
    result['source_results'] = str(folder.resolve())
    with Path(args.out).open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print('Frozen DWA preset:', result['preset'])

if __name__ == '__main__':
    main()
