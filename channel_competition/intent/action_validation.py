"""Full episodes on predeclared new geometry, phase and second-body motions."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import argparse
import json
from pathlib import Path
import shutil
from .action_study import ROOT,job
from .experiment import write_json
from channel_competition.dynamic_experiment import navigate


def main():
    global ROOT
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT)
    ROOT=parser.parse_args().root
    folder=ROOT/'validation';folder.mkdir(exist_ok=False)
    plan=json.loads((ROOT/'execution_fix/protocol.json').read_text())['plan']
    plan.pop('checkpoint_steps',None);plan['audit_windows']=[]
    plan['continuation'].update(reserve_clock='legacy',recovery_curves=False,
        recovery_origin=False,absolute_reserve=False,prediction_model='history')
    plan['intent_model_folder']=str((ROOT/'public_training').resolve())
    cases=[dict(seed=31341,spec=dict(name='persistent_long',dynamic=True,occlusion=True,
        length=8.6,phase=.35,mirror=-1,second_motion='persistent')),
        dict(seed=31342,spec=dict(name='independent_short',dynamic=True,occlusion=True,
        length=7.6,phase=1.15,mirror=1,second_motion='independent',second_phase=.7)),
        dict(seed=31343,spec=dict(name='independent_mirror',dynamic=True,occlusion=True,
        length=8.3,phase=2.25,mirror=-1,second_motion='independent',second_phase=2.4))]
    methods=['cost_only','action_evidence','action_feedforward','action_single','action_split']
    write_json(folder/'protocol.json',dict(independent=True,cases=cases,methods=methods,plan=plan,
        scope='three new paired conditions; no reliability estimate from three scenarios',
        frozen='all weights, parameters, contact/arrival/completion thresholds and cases fixed before execution',
        comparison='five methods share the retained public policy and permissions; all attempted public revisions regressed and remain separate development ablations',
        decision='zero changes or identical physical trajectories mean zero increment; retain every failure; no tuning after results'))
    snapshot=folder/'source';snapshot.mkdir()
    paths=list(Path('channel_competition/intent').glob('*.py'))+[Path('channel_competition/dynamic_experiment.py')]
    paths += [Path('common/go2w')/name for name in ('dynamic_continuation.py','dynamic_navigation.py','dynamic_sensing.py','checkpoint.py')]
    for path in paths:
        destination=snapshot/path;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,destination)
    for path in (ROOT/'public_training').glob('*.pt'):shutil.copy2(path,snapshot/path.name)
    jobs=[]
    for case in cases:
        for method in methods:
            settings=deepcopy(plan)
            if method=='legacy_public':
                settings['continuation'].update(reserve_clock='legacy',recovery_curves=False,
                    recovery_origin=False,prediction_model='history')
            jobs.append(job(folder,method,'cost_only' if method=='legacy_public' else method,settings,case))
    rows=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(navigate,jobs):
            rows.append(row);write_json(folder/'episodes.json',rows)
    write_json(folder/'completion.json',dict(completed=len(rows),expected=len(jobs),
        tuning_after_results=False,simulated_seconds=sum(r['simulated_seconds'] for r in rows),
        wall_seconds=sum(r['wall_seconds'] for r in rows)))


if __name__=='__main__':main()
