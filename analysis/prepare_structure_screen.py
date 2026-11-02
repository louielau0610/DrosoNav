"""Freeze the P1-S map tasks after the observed P1 navigation-gain cue."""
import copy
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ['ours_neural_shuffled_101','ours_neural_shuffled_202',
            'ours_neural_shuffled_303','ours_neural_none']

def main():
    reference = ROOT/'results/nav_structure_v1/p1_complete_20261026'
    screen = json.loads((reference/'screen_summary.json').read_text())
    if not screen['maps']['navigation_gain_cue']:
        raise ValueError('P1-S requires the observed navigation-gain cue')
    original = json.loads((reference/'reference_schedule.json').read_text())
    tasks = [copy.deepcopy(t) for t in original['tasks'] if t['scene'] in ('M0','M1','M3') and t['perturbation']['kind']=='none']
    rng=random.Random(original['task_generation_seed']);trials=[]
    for task in tasks:
        task['profiles']=PROFILES.copy();rng.shuffle(task['profiles'])
        for profile in task['profiles']:
            trials.append(dict(task_id=task['task_id'],profile=profile,
                               graph_seed=0 if profile=='ours_neural_none' else int(profile.rsplit('_',1)[1]),dwa_preset=None))
    manifest=dict(schema=1,batch_id='nav_structure_v1_p1s_maps',stage='p1_s',
                  task_generation_seed=original['task_generation_seed'],tasks=tasks,trials=trials,
                  reference_results=str(reference.relative_to(ROOT)),
                  selection_reason='M0 normal reference, M3 gain across all three instances, M1 easier geometric control; exclude M2 floor. Reuse unchanged geometry, endpoints, simulation seeds, original graph/DWA/simple results and existing static checks.',
                  notes=['36 new structure trials only; existing matched frozen readouts; no training.',
                         'No local masks, no map guidance, unchanged LIF/CSR/CPP and two-stage timing.'])
    path=ROOT/'profiles/experiments/nav_structure_v1/p1_s_maps.json'
    with path.open('x',encoding='utf-8') as stream:json.dump(manifest,stream,indent=2)
    print('Frozen P1-S conditions:',len(tasks),'new trials:',len(trials),path)

if __name__=='__main__':main()
