"""Post-hoc contribution diagnostic on the same fresh scenes, no training."""
import argparse
import json
from research.flynav_v03.features import ROOT
from research.flynav_v03.dopamine import DopamineMemory
from research.flynav_v03.dopamine_run import rollout,dump
from research.flynav_v03.formal import save_rows


def run(out):
    cfg=json.loads((out/'config.json').read_text())
    config=json.loads((ROOT/'research/flynav_v03/dopamine_config.json').read_text())
    memory=DopamineMemory(config,41)
    folder=out/'goal_only';folder.mkdir(exist_ok=False)
    rows=[]
    for scene in json.loads((out/'closed_loop/scenes.json').read_text()):
        metrics,log,_=rollout(memory,scene,cfg,plastic=False,explore=False)
        rows.append(dict(model='GoalOnly',seed=0,condition='clean',scene=scene['seed'],**metrics))
        dump(folder/f'{scene["seed"]}.json',dict(scene=scene,trajectory=log))
    save_rows(out/'goal_only.csv',rows)
    print('GoalOnly diagnostic:',sum(r['success'] for r in rows),'/',len(rows),'goals;',sum(r['collision'] for r in rows),'contacts',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();run(ROOT/a.out)
