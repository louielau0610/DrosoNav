"""Full-state branching and fixed-protocol action-value experiments."""
import argparse
import gzip
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from channel_competition.dynamic_experiment import navigate
from .experiment import write_json

ROOT = Path('channel_competition/results/intent_action_03')
OLD = Path('channel_competition/results/intent_decision_02')


def configuration():
    protocol=json.loads((OLD/'validation/protocol.json').read_text(encoding='utf-8'))
    protocol['plan']['continuation']['reserve_clock']='legacy'
    protocol['plan']['continuation']['prediction_model']='history'
    protocol['plan']['continuation']['recovery_curves']=False
    return protocol['plan'], protocol['cases'][0]


def job(folder, label, name, plan, case, video=True):
    item=dict(backend='ordinary',contexts=2,steering='pfl',navigator='continuation',intent=name)
    return (folder,label,item,case['spec'],case['seed'],plan,video)


def read_trace(path):
    with gzip.open(path,'rb') as stream:return pickle.load(stream)


def capture():
    folder=ROOT/'diagnosis';folder.mkdir(parents=True,exist_ok=False)
    plan,case=configuration()
    plan.update(audit_windows=[[7.,11.],[17.,29.]])
    write_json(folder/'protocol.json',dict(plan=plan,case=case,scope='development only; previously opened conditions',
        checkpoint_boundary='before sensors at absolute task tick; full MjData and Python object graph',
        decisions='one checked candidate override at branch tick; subsequent native closed loop'))
    rows=[]
    for name,times in [('cost_only',[7.,9.,10.2,18.,19.5,20.5,23.,27.4]),
                       ('decision_single',[10.2,18.,19.5,20.5,27.4])]:
        plan['checkpoint_steps']=[round(t/.02) for t in times]
        rows.append(navigate(job(folder,name,name,plan,case)))
        write_json(folder/'episodes.json',rows)


def equivalence():
    folder=ROOT/'equivalence';folder.mkdir(exist_ok=False)
    plan,case=configuration()
    original=ROOT/'diagnosis'
    rows=[]
    for name in ('cost_only','decision_single'):
        plan.update(resume_checkpoint=str(original/f'{name}_step510.pkl.gz'),audit_windows=[[7.,11.],[17.,29.]])
        row=navigate(job(folder,name,name,plan,case))
        a=np.load(original/f'{name}_phase_shift_s29121.npz');b=np.load(row['source'])
        keys=['time','pose','command','desired','measured','heading_variance','planned_path',
              'actor_centers','pi_integral','terminal_integral','video_qpos','video_mocap']
        differences={k:float(np.max(np.abs(a[k]-b[k]))) if a[k].shape==b[k].shape else None for k in keys}
        rows.append(dict(method=name,maximum_absolute_differences=differences,
            exact=all(v==0. for v in differences.values()),row=row))
        write_json(folder/'equivalence.json',rows)
        if not rows[-1]['exact']:raise AssertionError('Full-state replay diverged')


def branches():
    folder=ROOT/'branches';folder.mkdir(exist_ok=False)
    plan,case=configuration()
    plan.update(resume_checkpoint=str(ROOT/'diagnosis/cost_only_step510.pkl.gz'),
                audit_windows=[[10.2,11.],[17.,23.]])
    # All existed and were checked at the same 10.2 s state. 17 vs 29 isolates
    # geometry; 28 vs 29 and 24/25/26 isolate departure with fixed geometry/speed.
    actions=[17,29,24,25,26,36]
    write_json(folder/'protocol.json',dict(actions=actions,source_state=plan['resume_checkpoint'],
        continuation='unmodified public closed loop after one candidate intervention',
        comparison='17/29 geometry, 28/29 delay, 24/25/26 delay, 36 existing reverse',
        censoring='keep full episode; interaction endpoint computed from tail clearance and subsequent feasible action'))
    rows=[]
    for candidate in actions:
        plan['branch_override']=dict(step=510,candidate=candidate)
        rows.append(navigate(job(folder,f'action{candidate}','cost_only',plan,case)))
        write_json(folder/'episodes.json',rows)


def public_fix(curves=False,model='history',origin=False,execution=False):
    folder=ROOT/('execution_fix' if execution else 'origin_fix' if origin else 'damped_fix' if model=='damped' else 'recovery_fix' if curves else 'public_fix');folder.mkdir(exist_ok=False)
    protocol=json.loads((OLD/'validation/protocol.json').read_text(encoding='utf-8'))
    plan=protocol['plan'];plan['continuation']['reserve_clock']='arrival'
    plan['continuation']['recovery_curves']=curves
    plan['continuation']['prediction_model']=model
    plan['continuation']['recovery_origin']=origin
    if execution:
        plan['continuation'].update(reserve_clock='legacy',absolute_reserve=True)
    plan.update(audit_windows=[[0.,30.]],checkpoint_steps=[250,510,900])
    cases=protocol['cases']+[dict(seed=21301,spec=dict(name='original_development',
        dynamic=True,occlusion=True,length=8.,phase=0.,mirror=1))]
    write_json(folder/'protocol.json',dict(plan=plan,cases=cases,scope='public correction development and branch sources; no neural changes'))
    rows=[];jobs=[]
    for case in cases:
        label=f'public_s{case["seed"]}'
        jobs.append(job(folder,label,'cost_only',plan,case))
    with ProcessPoolExecutor(max_workers=2) as pool:
        for row in pool.map(navigate,jobs):
            rows.append(row);write_json(folder/'episodes.json',rows)


def recovery_fix():
    public_fix(curves=True)


def damped_fix():
    public_fix(curves=True,model='damped')


def origin_fix():
    public_fix(curves=True,origin=True)


def execution_fix():
    public_fix(curves=False,origin=True,execution=True)


def forecast_probe():
    rows=[]
    for name,steps in [('cost_only',[350,450,510,900,975,1025]),('decision_single',[510,900,975,1025])]:
        for step in steps:
            payload=read_trace(ROOT/'diagnosis'/f'{name}_step{step}.pkl.gz')
            state=payload['state'];nav=state['navigator'];tracks=state['tracks'];course=state['course']
            nav.crossing_axes(tracks,step)
            for model in ('history','damped'):
                nav.p.prediction_model=model
                for forecast in nav.forecasts(tracks,step,np.array([.3,.6,1.2,2.4])):
                    j=('crossing','occupying').index(forecast['identity'])
                    for k,horizon in enumerate((.3,.6,1.2,2.4)):
                        actual=course.centers(step*.02+horizon)[j]
                        error=np.linalg.norm(actual-forecast['centers'][k])
                        boundary=forecast['radius'][k]-forecast['physical_radius']
                        rows.append(dict(source=name,step=step,model=model,object=forecast['identity'],
                            horizon_s=horizon,error_m=float(error),boundary_m=float(boundary),covered=bool(error<=boundary)))
    summary={model:{str(h):dict(rmse_m=float(np.sqrt(np.mean([r['error_m']**2 for r in rows if r['model']==model and r['horizon_s']==h]))),
        coverage=float(np.mean([r['covered'] for r in rows if r['model']==model and r['horizon_s']==h]))) for h in (.3,.6,1.2,2.4)}
        for model in ('history','damped')}
    write_json(ROOT/'forecast_probe.json',dict(scope='pre-sensor checkpoint forecasts; ten selected development states, not calibrated coverage',rows=rows,summary=summary))
    print(summary)


def replay_detail():
    from copy import deepcopy
    folder=ROOT/'detail';folder.mkdir(exist_ok=False);base,case=configuration();rows=[]
    write_json(folder/'protocol.json',dict(scope='short diagnostic replay, no changed decision; original cases remain development'))
    for name,step,end in [('cost_only',350,9.1),('decision_single',900,21.1)]:
        plan=deepcopy(base);plan.update(resume_checkpoint=str(ROOT/'diagnosis'/f'{name}_step{step}.pkl.gz'),
            deadline_s=end,audit_windows=[[step*.02,end]])
        row=navigate(job(folder,name,name,plan,case,video=False))
        a=np.load(ROOT/'diagnosis'/Path(row['source']).name);b=np.load(row['source'])
        row['exact_prefix']=all(np.array_equal(a[k][:len(b[k])],b[k],equal_nan=True) for k in ('pose','command','desired','heading_variance'))
        if not row['exact_prefix']:raise AssertionError('Detailed replay changed the original behavior')
        rows.append(row);write_json(folder/'episodes.json',rows)


def earliest_detail():
    from copy import deepcopy
    folder=ROOT/'detail_earliest';folder.mkdir(exist_ok=False);base,case=configuration();rows=[]
    write_json(folder/'protocol.json',dict(scope='reconstruct first 3.5 s loss and 16.2 s second loss; no intervention or retuning'))
    for name,step,end,begin in [('cost_only',None,3.7,3.3),('cost_only',510,16.4,15.8),('decision_single',510,16.4,15.8)]:
        plan=deepcopy(base);plan.update(deadline_s=end,audit_windows=[[begin,end]])
        if step is not None:plan['resume_checkpoint']=str(ROOT/'diagnosis'/f'{name}_step{step}.pkl.gz')
        label=f'{name}_{int(end*10)}';row=navigate(job(folder,label,name,plan,case,video=False))
        a=np.load(ROOT/'diagnosis'/f'{name}_phase_shift_s29121.npz');b=np.load(row['source'])
        row['exact_prefix']=all(np.array_equal(a[k][:len(b[k])],b[k],equal_nan=True) for k in ('pose','command','desired','heading_variance'))
        if not row['exact_prefix']:raise AssertionError('Earliest-loss replay changed behavior')
        rows.append(row);write_json(folder/'episodes.json',rows)


def recovery_branches():
    from copy import deepcopy
    folder=ROOT/'recovery_branches';folder.mkdir(exist_ok=False)
    plan,case=configuration();jobs=[]
    for name,step,actions in [('cost_only',900,[1,2]),('decision_single',975,[0,2])]:
        for action in actions:
            branch=deepcopy(plan)
            branch.update(resume_checkpoint=str(ROOT/'diagnosis'/f'{name}_step{step}.pkl.gz'),
                branch_override=dict(step=step,recovery_action=action),audit_windows=[[18.,23.]])
            jobs.append(job(folder,f'{name}_{step}_recovery{action}',name,branch,case))
    write_json(folder/'protocol.json',dict(branches=[dict(label=j[1],settings=j[5]) for j in jobs],
        scope='existing emergency action intervention at one replanning tick; uncertified stays uncertified'))
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(navigate,jobs))
    write_json(folder/'episodes.json',rows)


def analyse():
    from common.go2w.coordination_task import rectangle,polygon_clearance,FOOTPRINT
    folder=ROOT/'diagnosis';episodes=json.loads((folder/'episodes.json').read_text())
    output=[]
    for row in episodes:
        a=np.load(row['source']);frames=read_trace(row['diagnostic_trace']);times=a['time']+.02
        original=np.load(OLD/'validation'/Path(row['source']).name)
        same={k:bool(np.array_equal(a[k],original[k],equal_nan=True)) for k in ('pose','command','desired','time')}
        object_rows={}
        for j,name in enumerate(('crossing','occupying')):
            half=([.23,.30],[.28,.34])[j]
            clear=np.array([polygon_clearance(rectangle(p[:2],FOOTPRINT,p[2]),rectangle(c[j],half,0.))
                            for p,c in zip(a['pose'],a['actor_centers'])])
            negative=np.flatnonzero(clear<0.)
            object_rows[name]=dict(minimum_footprint_clearance_m=float(clear.min()),
                first_negative_footprint_time_s=float(times[negative[0]]) if len(negative) else None)
        errors=[];transitions=[];recoveries=[];response=[]
        for i,f in enumerate(frames):
            t=f['time_s'];selected=f['selected']
            if i and f['step']-frames[i-1]['step']==5 and frames[i-1]['feasible'].any() and not f['feasible'].any():
                transitions.append(dict(time_s=t,previous_time_s=frames[i-1]['time_s'],
                    nominal_rejected=int((f['near_nominal']<.12).sum()),
                    boundary_only=int(((f['near']<.12)&(f['near_nominal']>=.12)).sum()),
                    backup_failed=int((~f['backup_safe']).sum()),
                    endpoint_rejected=int((~f['backup']['stopping_place']).sum())))
            if f['last']['recovery']:
                elapsed=(f['step']-f['reserve_step'])*.02
                expected=f['reserve_commands'][min(int(np.floor((elapsed+1e-9)/.12)),len(f['reserve_commands'])-1)]
                recoveries.append(dict(time_s=t,origin_s=f['reserve_step']*.02,
                    reused=f['last']['reserve_reused'],certified=f['last']['backup_available'],
                    desired=f['desired'].tolist(),scheduled=expected.tolist(),
                    schedule_error=float(np.linalg.norm(f['desired']-expected)),
                    target=f['paths'][-1,selected].tolist()))
            for horizon in (.3,.6,1.2):
                idx=int(np.searchsorted(times,t+horizon-1e-9))
                if idx>=len(times):continue
                begin=int(np.searchsorted(a['time'],t-1e-9))
                predicted=f['pose'].copy();velocity=a['true_twist'][max(0,begin-1)].copy()
                for command in a['command'][begin:idx+1]:
                    velocity+=(1-np.exp(-.02/.28))*(command-velocity)
                    predicted[2]+=velocity[1]*.02
                    predicted[:2]+=velocity[0]*.02*np.array([np.cos(predicted[2]),np.sin(predicted[2])])
                plan_path=f['paths'][:,selected];plan_times=np.r_[0.,f['times']]
                if f['last']['recovery']:
                    # The executed plan is the recovery queue, not the rejected
                    # nominal route that happened to supply a candidate index.
                    pp=f['observed'].copy();vv=f['measured'].copy();plan_path=[pp.copy()]
                    age=int(np.ceil((f['step']-f['reserve_step'])*.02/.12))
                    indices=np.minimum(age+np.arange(len(f['reserve_commands'])),len(f['reserve_commands'])-1)
                    for command in f['reserve_commands'][indices]:
                        vv+=(1-np.exp(-.12/.28))*(command-vv)
                        pp[2]+=vv[1]*.12;pp[:2]+=vv[0]*.12*np.array([np.cos(pp[2]),np.sin(pp[2])])
                        plan_path.append(pp.copy())
                    plan_path=np.asarray(plan_path);plan_times=np.arange(len(plan_path))*.12
                planned=np.array([np.interp(horizon,plan_times,plan_path[:,d]) for d in range(3)])
                response.append(dict(time_s=t,horizon_s=horizon,
                    actual_command_response_error_m=float(np.linalg.norm(predicted[:2]-a['pose'][idx,:2])),
                    planned_execution_error_m=float(np.linalg.norm(planned[:2]-a['pose'][idx,:2])),
                    actual= a['pose'][idx].tolist(),command_conditioned=predicted.tolist(),plan=planned.tolist()))
                for forecast in f['forecasts']:
                    j=('crossing','occupying').index(forecast['identity'])
                    prediction=np.array([np.interp(horizon,f['times'],forecast['centers'][:,d]) for d in range(2)])
                    radius=np.interp(horizon,f['times'],forecast['radius'])-forecast['physical_radius']
                    errors.append(dict(time_s=t,horizon_s=horizon,object=forecast['identity'],
                        mean=prediction.tolist(),actual=a['actor_centers'][idx,j].tolist(),
                        boundary_m=float(radius),error_m=float(np.linalg.norm(prediction-a['actor_centers'][idx,j]))))
        specific=next(f for f in frames if f['step']==510)
        actions=[dict(candidate=i,route=specific['routes'][i].tolist(),speed=float(specific['speeds'][i]),
            wait_s=max(0.,(specific['departure'][i]-510)*.02),cost=float(specific['cost'][i]),
            feasible=bool(specific['feasible'][i])) for i in (17,24,25,26,28,29,36)]
        output.append(dict(method=row['method'],reproduction_exact=same,objects=object_rows,
            contact_events=row['contact_events'],first_loss_transitions=transitions,
            recoveries=recoveries,forecasts=errors,response=response,actions_at_10_2=actions))
    write_json(ROOT/'diagnosis/analysis.json',output)
    print([{k:r[k] for k in ('method','reproduction_exact','objects','first_loss_transitions')} for r in output])


def main():
    global ROOT
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['capture','equivalence','branches','analyse','public_fix','recovery_fix','origin_fix','execution_fix','damped_fix','forecast_probe','recovery_branches','replay_detail','earliest_detail'])
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args();ROOT=args.root;globals()[args.stage]()


if __name__=='__main__':main()
