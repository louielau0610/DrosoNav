"""Identify the legged Go2 planar response from frozen-policy empty-floor runs."""
import argparse
from pathlib import Path
import time

import numpy as np

from common.experiment import save_json
from common.go2.base import Go2Base
from common.go2.response import DEFAULT_CALIBRATION
from common.go2.response_probe import response_features


def calibrate(folder,output=DEFAULT_CALIBRATION):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();simulated=0.;records={};samples={}
    schedules=dict(
        speed_curve=[[v,0.] for v in (0.,.025,.075,.15,.3,.6,.9,.6,.3,.075,0.,-.075,-.15,-.25,0.)],
        turn_curve=[[0.,w] for w in (.3,-.3,.8,-.8,1.1,-1.1,0.)]+
                   [[.3,.5],[.6,.8],[.6,-.8],[.9,1.1],[.9,-1.1],[0.,0.]],
        holdout=[[.45,.2],[.75,-.4],[.12,.5],[-.12,-.4],[0.,0.],[.6,.6],[0.,0.]])
    for index,(name,commands) in enumerate(schedules.items()):
        base=Go2Base();base.set_friction(.8);base.prepare(91601+index)
        audit=base.audit();initial=base.measure()
        state=np.array([initial['vx_mps'],initial['yaw_rate_rps'],initial['vy_mps']])
        rows=[];segments=[]
        gids=np.flatnonzero((base.model.geom_bodyid!=0)&((base.model.geom_contype!=0)|(base.model.geom_conaffinity!=0)))
        corners=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
        local=base.model.geom_aabb[gids,:3,None]+base.model.geom_aabb[gids,3:,None]*corners.T[None]
        for values in commands:
            command=np.asarray(values)
            start=len(rows)
            for _ in range(40):
                measurements=[]
                for _ in range(5):
                    base.step([command[0],0.,command[1]])
                    measurements.append(base.measure())
                current=np.array([[m['vx_mps'],m['yaw_rate_rps'],m['vy_mps']] for m in measurements]).mean(0)
                world=np.einsum('gij,gjk->gik',base.data.geom_xmat[gids].reshape(-1,3,3),local)+base.data.geom_xpos[gids,:,None]
                relative=np.einsum('ij,gjk->gik',base.data.xmat[base.base_id].reshape(3,3).T,
                                   world-base.data.xpos[base.base_id,:,None])
                extents=np.abs(relative[:,:2]).max(axis=(0,2))
                rows.append((state.copy(),current,command.copy(),
                    np.mean([m['speed_mps'] for m in measurements]),
                    max(m['tilt_rad'] for m in measurements),min(m['height_m'] for m in measurements),extents))
                state=current
            tail=np.array([r[1] for r in rows[-20:]])
            segments.append(dict(command=values,start_step=start,end_step=len(rows),
                tail_mean_twist=tail.mean(0).tolist(),tail_mean_speed_mps=float(np.mean([r[3] for r in rows[-20:]]))))
        a={key:np.asarray([r[j] for r in rows]) for j,key in enumerate(
            ('previous','measured','command','speed','tilt','height','collision_half_extents'))}
        np.savez_compressed(folder/f'{name}.npz',**a)
        samples[name]=a;simulated+=base.data.time
        records[name]=dict(platform='Go2',seed=91601+index,segments=segments,
            max_tilt_rad=float(a['tilt'].max()),min_height_m=float(a['height'].min()),
            sampled_collision_half_extents_m=a['collision_half_extents'].max(0).tolist(),
            scope='Body-frame collision-geometry bounding boxes sampled at 10 Hz; observed envelope, not a universal gait bound')
        print(name,records[name]['max_tilt_rad'],records[name]['min_height_m'],flush=True)
    fit_names=('speed_curve','turn_curve')
    features={name:np.stack([response_features(s,c,9) for s,c in zip(a['previous'],a['command'])]) for name,a in samples.items()}
    x=np.concatenate([features[name] for name in fit_names]);y=np.concatenate([samples[name]['measured'] for name in fit_names])
    matrix=np.zeros((3,9))
    for j,indices in enumerate(([0,3,5,7,8],[1,4,3,7],[2,4,6,7])):
        matrix[j,indices]=np.linalg.lstsq(x[:,indices],y[:,j],rcond=None)[0]
    checks={}
    for name,a in samples.items():
        state=a['previous'][0].copy();predicted=[]
        for command in a['command']:
            state=matrix@response_features(state,command,9);predicted.append(state.copy())
        checks[name]=dict(one_step_rmse=np.sqrt(np.mean((features[name]@matrix.T-a['measured'])**2,0)).tolist(),
            recursive_rmse=np.sqrt(np.mean((np.asarray(predicted)-a['measured'])**2,0)).tolist())
    result=dict(platform='Go2',locomotion='legged',body_policy='rl_sar go2/robot_lab',
        body_response=matrix.tolist(),residual_std=np.std(y-x@matrix.T,axis=0).tolist(),samples=len(y),step_s=.1,
        features=['forward','yaw_rate','lateral','command_forward','command_yaw','tanh_forward_0.1','command_product','constant','tanh_forward_0.1_squared'],
        targets=['forward','yaw_rate','lateral'],sources=[str(folder/f'{name}.npz') for name in fit_names],
        withheld_fit_source=str(folder/'holdout.npz'),response_checks=checks,
        fitted_zero_command_equilibrium=np.linalg.solve(np.eye(3)-matrix[:,:3],matrix[:,7]).tolist(),
        randomization='Each fitted coefficient multiplied by an independent uniform factor 0.95-1.05 per episode',
        scope='Legged Go2 empty-floor development fit, -0.25 to 0.9 m/s and +/-1.1 rad/s commands; gait phase and contact transients remain approximate; not independent navigation validation',
        new_optimizer_steps=0,body_policy_training=False)
    save_json(output,result)
    save_json(folder/'response.json',records)
    save_json(folder/'protocol.json',dict(platform='Go2',body_budget=audit,output=str(output),segment_seconds=4.,
        step_s=.1,fit_sequences=list(fit_names),withheld_sequence='holdout',physical_episodes=len(samples),
        physical_simulated_seconds=simulated,wall_seconds=time.perf_counter()-started,
        new_optimizer_steps=0,body_response_fits=1,currency_cost=None))
    print('calibration',str(output),checks,flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='New response measurement directory')
    parser.add_argument('--calibration',type=Path,default=DEFAULT_CALIBRATION)
    args=parser.parse_args()
    calibrate(args.output,args.calibration)


if __name__=='__main__':main()
