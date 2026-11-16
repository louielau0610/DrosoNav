"""Small empty-floor body-response check; no navigation or body-policy training."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from common.experiment import save_json
from common.go2.base import Go2Base, require_go2_record
from common.go2.response import load_response


def response_features(state,command,feature_count=8):
    curved=np.tanh(command[0]/.1)
    features=np.r_[state,command,curved,command.prod(),1.]
    return np.r_[features,curved**2] if feature_count==9 else features


def probe(folder,calibration,low_speed=False,speed_sweep=False,cruise_speed=False):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    coefficients=np.asarray(load_response(calibration)['body_response'])
    equilibrium=np.linalg.solve(np.eye(3)-coefficients[:,:3],coefficients[:,7])
    records={};started=time.perf_counter();simulated=0.
    schedules={'zero':[(12.,[0.,0.])],
               'forward_stop':[(4.,[.3,0.]),(8.,[0.,0.])],
               'turn_stop':[(4.,[.3,.5]),(8.,[0.,0.])]}
    if low_speed:
        schedules={name:[(4.,[speed,0.]),(4.,[0.,0.])] for name,speed in
                   (('reverse_small',-.075),('reverse_larger',-.15),('forward_small',.075))}
    if speed_sweep:
        schedules={name:[(4.,[speed,0.]) for speed in speeds] for name,speeds in (
            ('forward_curve',(.025,.05,.1,.15,.225,.3,0.)),
            ('reverse_curve',(-.025,-.05,-.1,-.125,-.2,-.25,0.)),
            ('speed_holdout',(.06,-.085,.12,-.175,0.)))}
    if cruise_speed:
        schedules={
            'cruise_straight':[(4.,[speed,0.]) for speed in (.3,.6,.75,.9,0.)],
            'cruise_turn_stop':[(4.,command) for command in
                ([.6,0.],[.6,.5],[.6,-.5],[.75,.8],[0.,0.])],
        }
    for index,(name,schedule) in enumerate(schedules.items()):
        base=Go2Base();base.set_friction(.8);base.prepare(90601+index)
        before=base.measure()
        state=np.array([before['vx_mps'],before['yaw_rate_rps'],before['vy_mps']])
        predicted=state.copy();rows=[]
        for duration,values in schedule:
            command=np.asarray(values)
            for _ in range(round(duration/.1)):
                measurements=[]
                for _ in range(5):
                    base.step([command[0],0.,command[1]])
                    measurements.append(base.measure())
                current=np.array([[m['vx_mps'],m['yaw_rate_rps'],m['vy_mps']] for m in measurements]).mean(0)
                one_step=coefficients@response_features(state,command,coefficients.shape[1])
                predicted=coefficients@response_features(predicted,command,coefficients.shape[1])
                rows.append((state.copy(),current,command.copy(),one_step,predicted.copy(),
                             [measurements[-1]['x_m'],measurements[-1]['y_m']],
                             np.mean([m['speed_mps'] for m in measurements]),
                             max(m['tilt_rad'] for m in measurements),
                             min(m['height_m'] for m in measurements)))
                state=current
        arrays={key:np.asarray([r[j] for r in rows]) for j,key in enumerate(
            ('previous','measured','command','one_step','recursive','xy','speed','tilt','height'))}
        np.savez_compressed(folder/f'{name}.npz',**arrays)
        tail=arrays['measured'][-20:]
        record=dict(seed=90601+index,schedule=schedule,tail_mean_twist=tail.mean(0).tolist(),
                    driven_tail_mean_twist=arrays['measured'][20:40].mean(0).tolist(),
                    driven_tail_mean_prediction=arrays['recursive'][20:40].mean(0).tolist(),
                    tail_mean_speed_mps=float(arrays['speed'][-20:].mean()),
                    tail_below_arrival_speed_fraction=float((arrays['speed'][-20:]<.04).mean()),
                    tail_mean_prediction=arrays['recursive'][-20:].mean(0).tolist(),
                    one_step_rmse=np.sqrt(np.mean((arrays['one_step']-arrays['measured'])**2,0)).tolist(),
                    zero_interval_one_step_bias=(arrays['one_step'][arrays['command'][:,0]==0]-arrays['measured'][arrays['command'][:,0]==0]).mean(0).tolist(),
                    tail_translation_m=float(np.linalg.norm(arrays['xy'][-1]-arrays['xy'][-21])))
        offset=0;segments=[]
        for duration,command in schedule:
            end=offset+round(duration/.1);tail_slice=slice(end-20,end)
            segments.append(dict(command=command,start_step=offset,end_step=end,
                measured_tail_twist=arrays['measured'][tail_slice].mean(0).tolist(),
                predicted_tail_twist=arrays['recursive'][tail_slice].mean(0).tolist(),
                max_tilt_rad=float(arrays['tilt'][offset:end].max()),
                min_height_m=float(arrays['height'][offset:end].min())))
            offset=end
        record['segments']=segments
        records[name]=record;simulated+=base.data.time
        save_json(folder/'response.json',records)
        print(name,json.dumps(record),flush=True)
    save_json(folder/'protocol.json',dict(platform='Go2',calibration=str(calibration),step_s=.1,friction=.8,
        fitted_zero_command_equilibrium=equilibrium.tolist(),
        fitted_zero_command_translation_speed_mps=float(np.linalg.norm(equilibrium[[0,2]])),
        physical_episodes=len(schedules),physical_simulated_seconds=simulated,wall_seconds=time.perf_counter()-started,
        new_optimizer_steps=0,scope='Empty-floor development response, frozen body policy; no navigation, threshold change or refit',
        speed_sweep=speed_sweep,cruise_speed=cruise_speed,
        held_out_sequence='speed_holdout' if speed_sweep else None,currency_cost=None))
    return records


def fit_offset(folder,calibration,output):
    """Refit only the affine offset from observed zero-command tails.

    Keep all response gains/time dependence. Actual residual forward motion is
    retained; this does not impose an artificial zero-velocity equilibrium.
    """
    folder=Path(folder)
    require_go2_record(json.loads((folder/'protocol.json').read_text(encoding='utf-8')))
    original=load_response(calibration)
    old=np.asarray(original['body_response']);new=old.copy()
    samples=[np.load(folder/f'{name}.npz') for name in ('zero','forward_stop','turn_stop')]
    offsets=np.concatenate([a['measured'][-20:]-a['previous'][-20:]@old[:,:3].T for a in samples])
    new[:,7]=offsets.mean(0)
    checks={}
    for name,a in zip(('zero','forward_stop','turn_stop'),samples):
        x=np.stack([response_features(s,c,old.shape[1]) for s,c in zip(a['previous'],a['command'])])
        checks[name]=dict(before_rmse=np.sqrt(np.mean((x@old.T-a['measured'])**2,0)).tolist(),
                         after_rmse=np.sqrt(np.mean((x@new.T-a['measured'])**2,0)).tolist())
    result={k:original[k] for k in ('platform','step_s','features','targets','randomization')}
    result.update(body_response=new.tolist(),sources=[str(folder/f'{name}.npz') for name in checks],samples=60,
        scope='Development offset-only correction from three empty-floor zero-command tails; original gains retained; not a full-range recalibration or independent validation',
        base_calibration=str(calibration),fitting='Mean measured next state minus original state response over last 2 seconds of each zero-command segment',
        fitted_zero_command_equilibrium=np.linalg.solve(np.eye(3)-new[:,:3],new[:,7]).tolist(),
        in_sample_response_checks=checks)
    save_json(output,result)
    print('offset_fit',json.dumps(dict(offset=new[:,7].tolist(),checks=checks)),flush=True)
    return result


def fit_speed_response(folder,calibration,output,extra_sources=()):
    """Fit straight-line forward response; keep yaw/lateral coefficients fixed.

    The sign-switching sequence is excluded from both least-squares fits.
    The even term represents measured forward/reverse asymmetry, not a rule
    applied to navigation commands or the frozen body policy.
    """
    folder=Path(folder);started=time.perf_counter()
    require_go2_record(json.loads((folder/'protocol.json').read_text(encoding='utf-8')))
    original=load_response(calibration)
    old=np.asarray(original['body_response'])
    sources=[folder/f'{name}.npz' for name in ('forward_curve','reverse_curve')]+list(extra_sources)
    for path in extra_sources:
        metadata=path.with_suffix('.json')
        if not metadata.exists():metadata=path.parent/'protocol.json'
        require_go2_record(json.loads(metadata.read_text(encoding='utf-8')))
    samples=[np.load(path) for path in sources]
    x=np.concatenate([np.stack([response_features(s,c,9) for s,c in zip(a['previous'],a['command'])]) for a in samples])
    y=np.concatenate([a['measured'][:,0] for a in samples])
    candidates={'offset_only':old}
    for name,indices in (('refit_odd',[0,3,5,7]),('asymmetric',[0,3,5,7,8])):
        matrix=np.column_stack((old,np.zeros(3))) if name=='asymmetric' and old.shape[1]==8 else old.copy()
        matrix[0]=0.
        matrix[0,indices]=np.linalg.lstsq(x[:,indices],y,rcond=None)[0]
        candidates[name]=matrix
    checks={}
    for path in [*sources,folder/'speed_holdout.npz']:
        a=np.load(path);checks[str(path)]={}
        changes=np.r_[0,np.flatnonzero(np.any(np.diff(a['command'],axis=0)!=0,axis=1))+1,len(a['command'])]
        for name,matrix in candidates.items():
            features=np.stack([response_features(s,c,matrix.shape[1]) for s,c in zip(a['previous'],a['command'])])
            state=a['previous'][0].copy();predicted=[]
            for command in a['command']:
                state=matrix@response_features(state,command,matrix.shape[1]);predicted.append(state.copy())
            predicted=np.asarray(predicted);error=predicted-a['measured']
            segments=[dict(command=a['command'][start].tolist(),
                measured_forward=float(a['measured'][end-20:end,0].mean()),
                predicted_forward=float(predicted[end-20:end,0].mean())) for start,end in zip(changes[:-1],changes[1:])]
            checks[str(path)][name]=dict(one_step_rmse=np.sqrt(np.mean((features@matrix.T-a['measured'])**2,0)).tolist(),
                recursive_rmse=np.sqrt(np.mean(error**2,0)).tolist(),segments=segments)
    new=candidates['asymmetric'];residual=np.std(y-x@new[0])
    result={k:original[k] for k in ('platform','step_s','targets','randomization')}
    result.update(body_response=new.tolist(),features=original['features'][:8]+['tanh_forward_0.1_squared'],
        residual_std=[float(residual),*original.get('residual_std',[None,None,None])[1:]],
        sources=[str(p) for p in sources],samples=len(y),base_calibration=str(calibration),
        fitted_zero_command_equilibrium=np.linalg.solve(np.eye(3)-new[:,:3],new[:,7]).tolist(),
        fitting='Least squares on forward state, command, tanh(command/0.1), constant and squared tanh; yaw/lateral unchanged',
        scope='Straight-command development calibration over -0.25 to +0.30 m/s; no validation of turning coupling or higher speed; zero drift and history dependence remain',
        withheld_fit_source=str(folder/'speed_holdout.npz'),response_checks=checks,
        refit_odd_forward_coefficients=candidates['refit_odd'][0].tolist(),
        new_optimizer_steps=0,additional_physical_episodes=0,fit_wall_seconds=time.perf_counter()-started)
    save_json(output,result)
    print('speed_fit',json.dumps(dict(coefficients=new[0].tolist(),samples=len(y),
        withheld_checks=checks[str(folder/'speed_holdout.npz')])),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--calibration',type=Path,default=Path('channel_competition/models/response.json'))
    parser.add_argument('--fit-offset',type=Path,help='Reuse this probe directory, fit only its zero-command offset and write a candidate JSON')
    parser.add_argument('--fit-speed',type=Path,help='Fit a forward-response candidate from two sweep curves; withhold speed_holdout')
    parser.add_argument('--fit-sources',type=Path,nargs='*',default=[],help='Additional saved straight-command NPZ sequences included in the speed fit')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--low-speed',action='store_true',help='Short signed low-command responses after an observed stopping failure')
    mode.add_argument('--speed-sweep',action='store_true',help='Two signed speed curves and one withheld sign-switching sequence; frozen body policy')
    mode.add_argument('--cruise-speed',action='store_true',help='0.3 to 0.9 m/s, combined turns and stopping; frozen body policy')
    args=parser.parse_args()
    if args.fit_offset:fit_offset(args.output,args.calibration,args.fit_offset)
    elif args.fit_speed:fit_speed_response(args.output,args.calibration,args.fit_speed,args.fit_sources)
    else:probe(args.output,args.calibration,args.low_speed,args.speed_sweep,args.cruise_speed)


if __name__=='__main__':main()
