"""Copy the six frozen tasks and save the ordered C/T/N schedules."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    source=ROOT/'profiles/experiments/nav_structure_v1/p1.json'
    old=json.loads(source.read_text())
    ids=[f'{scene}_Q{q}_normal' for scene in ('M0','M3') for q in range(3)]
    tasks=[next(t for t in old['tasks'] if t['task_id']==key) for key in ids]
    profiles={'C':'ours_mech_plain_turn','T':'ours_mech_no_continuous_tangent','N':'ours_mech_neural_history_reset'}
    out=ROOT/'profiles/experiments/nav_mechanism_v1';out.mkdir(parents=True,exist_ok=True)
    for stage,profile in profiles.items():
        manifest=dict(schema=1,batch_id='nav_mechanism_v1_'+stage,stage='mechanism_'+stage,
            task_source=str(source.relative_to(ROOT)),launch_limit_total=26,
            reference='results/nav_structure_v1/p1_complete_20261026',
            tasks=[dict(t,profiles=[profile]) for t in tasks],
            trials=[dict(task_id=key,profile=profile,fault='none',dwa_preset='balanced',graph_seed=0) for key in ids])
        (out/(stage+'.json')).write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Saved C, T, N: six copied tasks each, M0 then M3. No trials launched.')

if __name__=='__main__':main()
