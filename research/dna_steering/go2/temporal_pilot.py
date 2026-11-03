"""Small, fixed-budget effect prototype; no closed-loop policy training.

Historical identification is development data. New branches validate local
predictions only. Paired calibration is privileged counterfactual information,
not an onboard online-adaptation experiment.
"""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from scipy.optimize import lsq_linear
from .identification import SLICES, source_run, branch
from .temporal_recruitment import EffectPredictor, RecruitmentCell, MatureEffectMemory, HORIZONS, RADIUS

HERE = Path(__file__).parent
OLD = HERE.parent / "results/go2_sp_identification_20261103_01/raw"


def features(frame):
    s = SLICES
    g = np.r_[frame[s['base_v']] / .5, frame[s['com_v']] / .5,
              frame[s['omega']], frame[s['rpy']][:2], frame[s['height']] / .3]
    phase = frame[s['phase']]
    local = np.column_stack([np.sin(2*np.pi*phase), np.cos(2*np.pi*phase),
        frame[s['normal']] / 149.17, frame[s['q']].reshape(4,3),
        frame[s['dq']].reshape(4,3) / 15, frame[s['torque']].reshape(4,3) / 30,
        frame[s['raw']].reshape(4,2), frame[s['filtered']].reshape(4,2),
        [1,1,-1,-1], [1,-1,1,-1]])
    return g, local


def outcomes(frames):
    # Velocity and angular displacement are separate outcomes. COM avoids
    # interpreting swing-induced base recoil as whole-body propulsion.
    return np.concatenate([frames[..., SLICES['com_v']][..., :2],
        RADIUS * frames[..., SLICES['omega']][..., 2:3],
        (RADIUS / .24) * frames[..., SLICES['rpy']][..., 2:3]], -1)


def extract(frames, times):
    indices = [int(np.argmin(abs(times-h))) for h in HORIZONS]
    values = outcomes(frames[:, indices])
    width = frames[1::2, 0, SLICES['raw']] - frames[2::2, 0, SLICES['raw']]
    kernel = ((values[1::2]-values[2::2]) / np.diag(width)[:,None,None]).transpose(1,2,0)
    return kernel, indices, width


def development_fit(out):
    groups = {801: [], 802: [], 803: []}
    for path in sorted(OLD.glob('functional_memory_*_matched_nominal.npz')):
        seed = int(path.name.split('_')[2])
        with np.load(path) as z:
            for frames in z['frames'][:,0]:
                g, local = features(frames[0,0])
                k, _, _ = extract(frames, z['times'])
                groups[seed].append((g, local, k))
    tensors = lambda rows: [torch.tensor(np.stack(x), dtype=torch.float32) for x in zip(*rows)]
    g, local, k = tensors(groups[801]+groups[802])
    dg, dl, dk = tensors(groups[803])
    scale = k.square().mean((0,3), keepdim=True).sqrt().clamp_min(1e-5)
    torch.manual_seed(911)
    model = EffectPredictor()
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    history = []
    for step in range(400):
        pred = model(g, local)
        loss = ((pred-k/scale)**2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0 or step == 399:
            history.append(dict(step=step+1, training_loss=float(loss.detach())))
    model.eval()
    with torch.no_grad():
        pred = model(dg, dl)*scale
        errors = ((pred-dk)**2).mean((0,2,3)).sqrt().tolist()
        static = (k.mean(0)[None]-dk).square().mean((0,2,3)).sqrt().tolist()
    torch.save(dict(weights=model.state_dict(),scale=scale),out/'effect_predictor.pt')
    return model, scale, dict(training_anchors=len(g), development_anchors=len(dg),
        optimizer_updates=400, seed=911, parameter_count=sum(p.numel() for p in model.parameters()),
        development_rmse_by_horizon=errors, static_mean_rmse_by_horizon=static, history=history,
        status='Historical opened data, grouped by source policy seed; development only, no selection.')


def mechanism_checks():
    # Synthetic algebra checks, kept separate from actual MuJoCo measurements.
    rng = np.random.default_rng(912)
    k = rng.normal(size=(4,4,8))*.05
    u = np.zeros(8); u[2] = .02
    memory = MatureEffectMemory(k)
    memory.update(0,u,k[0]@u+np.ones(4)*.001,.02)
    assert np.array_equal(memory.kernel[1:], k[1:])
    assert np.array_equal(memory.kernel[0,:,:2], k[0,:,:2])
    try:
        memory.update(3,u,np.zeros(4),.02)
    except ValueError:
        pass
    else:
        raise AssertionError('Future outcome accepted')
    anchor = np.array([.3,.0]*4)
    target = rng.normal(size=(4,4))*.001
    cell = RecruitmentCell(steps=500).double()
    action, delta = cell(torch.tensor(k[None]),torch.tensor(target[None]),torch.tensor(anchor[None]))
    matrix = np.vstack([k.reshape(16,8),.01*np.eye(8)])
    answer = lsq_linear(matrix,np.r_[target.ravel(),np.zeros(8)],
        bounds=(np.maximum(-anchor,-.02),np.minimum(1-anchor,.02)),tol=1e-12)
    objective = lambda d: np.sum((matrix@d-np.r_[target.ravel(),np.zeros(8)])**2)
    excess = objective(delta.detach().numpy()[0])-objective(answer.x)
    assert excess < 1e-8
    assert bool(((action >= 0)&(action <= 1)).all())
    loss = action.square().sum(); loss.backward()
    assert cell.correction[-1].weight.grad.norm() > 0
    return dict(kind='synthetic implementation checks',future_information_rejected=True,
        unexcited_and_unmatured_entries_unchanged=True,bounded_readout_qp_objective_excess=float(excess),
        differentiable_recruitment=True)


def physical_probe(out, model, scale):
    rows=[]; count=0
    cell=RecruitmentCell(steps=64).double()
    # Two new source trajectories, one late anchor each. No parameter selection.
    for case, (speed, angle, phase0) in enumerate(((.22,.50,.23),(.26,-.50,.71))):
        profile=dict(id=case,speed=speed,angle=angle,phase0=phase0)
        plant,policy,anchors,tape,qposes,source=source_run('functional_memory',801,profile,'nominal')
        anchor=anchors[7]
        np.savez_compressed(out/f'source_{case}.npz',qpos=qposes,frames=source,tape=tape,
                            integration=anchor['integration'],torque=anchor['torque'],
                            qref=anchor['qref'],filtered=anchor['filtered'],
                            neural=anchor['neural'].numpy())
        nominal_kernel=None
        for condition in ('nominal','slow','FL_slip'):
            frames=[]
            for channel in [-1]+[j for j in range(8) for _ in (0,1)]:
                index=len(frames)
                direction=np.zeros(8)
                if channel >= 0: direction[channel]=1
                offset=0. if channel<0 else (.02 if index%2 else -.02)
                f,times,_=branch(plant,policy,anchor,profile,condition,tape,'tape',direction.reshape(4,2),offset)
                frames.append(f);count+=1
            frames=np.asarray(frames)
            truth,indices,width=extract(frames,times)
            if condition=='nominal': nominal_kernel=truth.copy()
            g,local=features(frames[0,0])
            with torch.no_grad():
                prior=(model(torch.tensor(g[None],dtype=torch.float32),
                    torch.tensor(local[None],dtype=torch.float32))*scale).numpy()[0]
            memory=MatureEffectMemory(prior)
            observed=outcomes(frames[:,indices])
            for j in range(8):
                for h in range(4):
                    memory.update(h,width[j],observed[1+2*j,h]-observed[2+2*j,h],HORIZONS[h])
            # Strong scalar-gain diagnostic is fitted using the entire measured
            # response, so its remaining error cannot be blamed on bad fitting.
            gain=np.sum(nominal_kernel*truth,axis=(0,1))/np.sum(nominal_kernel**2,axis=(0,1))
            scalar=nominal_kernel*gain
            mixes=np.array([[1,1,-1,1,-1,1,1,1],[-1,1,1,1,1,1,-1,1]],float)*.01
            raw=frames[0,0,SLICES['raw']]
            mix_frames=[];predictions=[]
            for delta in mixes:
                delta=np.clip(raw+delta,0,1)-raw
                f,_,_=branch(plant,policy,anchor,profile,condition,tape,'tape',delta.reshape(4,2),1.)
                count+=1;mix_frames.append(f)
                actual=outcomes(f[indices])-observed[0]
                predictions.append(dict(actual=actual,prior=prior@delta,calibrated=memory.kernel@delta,
                                        scalar=scalar@delta))
            # Local recruitment subproblem: same desired multi-window increment,
            # same bounds; QP uses the same calibrated model as the recurrent cell.
            target=(nominal_kernel[:,:,0]*.01)
            allowed=np.ones(8);allowed[:2]=0
            _,delta=cell(torch.tensor(memory.kernel[None]),torch.tensor(target[None]),
                         torch.tensor(raw[None]),allowed=torch.tensor(allowed[None]))
            delta=delta.detach().numpy()[0]
            f,_,_=branch(plant,policy,anchor,profile,condition,tape,'tape',delta.reshape(4,2),1.)
            count+=1
            design=np.vstack([memory.kernel[:,:,2:].reshape(16,6),.01*np.eye(6)])
            opt=lsq_linear(design,np.r_[target.ravel(),np.zeros(6)],
                bounds=(np.maximum(-raw[2:],-.02),np.minimum(1-raw[2:],.02)),tol=1e-12)
            qdelta=np.r_[0.,0.,opt.x]
            qf,_,_=branch(plant,policy,anchor,profile,condition,tape,'tape',qdelta.reshape(4,2),1.)
            count+=1
            rel=lambda x,y:float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-12))
            row=dict(case=case,condition=condition,anchor_time=anchor['t'],profile=profile,
                prior_kernel_relative_error=rel(prior,truth),
                calibrated_kernel_relative_error=rel(memory.kernel,truth),
                best_scalar_kernel_relative_error=rel(scalar,truth),
                mix_prior_relative_error=rel(np.array([p['prior'] for p in predictions]),np.array([p['actual'] for p in predictions])),
                mix_calibrated_relative_error=rel(np.array([p['calibrated'] for p in predictions]),np.array([p['actual'] for p in predictions])),
                mix_scalar_relative_error=rel(np.array([p['scalar'] for p in predictions]),np.array([p['actual'] for p in predictions])),
                target_norm=float(np.linalg.norm(target)),
                recruitment_relative_residual=rel(outcomes(f[indices])-observed[0],target),
                qp_relative_residual=rel(outcomes(qf[indices])-observed[0],target),
                recruitment_delta=delta.tolist(),qp_delta=qdelta.tolist(),
                height_min=float(min(frames[...,SLICES['height']].min(),f[:,SLICES['height']].min(),qf[:,SLICES['height']].min(),np.array(mix_frames)[...,SLICES['height']].min())))
            rows.append(row)
            np.savez_compressed(out/f'probe_{case}_{condition}.npz',frames=frames,times=times,
                mixes=np.asarray(mix_frames),recruitment=f,qp=qf,prior=prior,calibrated=memory.kernel,
                truth=truth,scalar=scalar,predictions=np.asarray([[p[k] for k in ('actual','prior','calibrated','scalar')] for p in predictions]))
            print(json.dumps(row),flush=True)
    return dict(source_episodes=2,anchors=2,anchor_conditions=6,physical_branches=count,rows=rows,
        scope='Local pulse mechanism pilot; paired calibration and nominal target use privileged branches. Not closed-loop adaptation evidence.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    archive=out/'source';archive.mkdir()
    for name in ('temporal_recruitment.py','temporal_pilot.py','identification.py','control.py','experiment.py','run.py'):
        shutil.copy2(HERE/name,archive/name)
    for name in ('policy.py','statistics.py'):
        shutil.copy2(HERE.parent/name,archive/name)
    (out/'protocol.json').write_text(json.dumps(dict(horizons=HORIZONS,training_steps=400,
        training_seeds=[801,802],development_seed=803,network_seed=911,new_source_policy_seed=801,
        source_profiles=[[.22,.50,.23],[.26,-.50,.71]],probe_amplitude=.02,
        core_training='effect predictor only; recruitment correction remains zero',
        privileged_calibration=True),indent=2),encoding='utf-8')
    checks=mechanism_checks()
    model,scale,fit=development_fit(out)
    result=dict(checks=checks,fit=fit,physics=physical_probe(out,model,scale))
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
