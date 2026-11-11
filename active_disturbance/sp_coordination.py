"""Per-leg mechanism diagnosis and joint action/recovery Pareto comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np

from active_disturbance.sp_experiment import save_json


def diagnose(folder):
    rows = json.loads((folder/'episodes.json').read_text(encoding='utf-8'))
    lookup = {(r['parameter_set'],r['method'],r['seed'],r['active'],r['disturbed']):r for r in rows if r['scenario']=='B'}
    output = []
    for row in rows:
        if row['scenario']!='B' or not row['active'] or not row['disturbed']:
            continue
        clean = lookup[(row['parameter_set'],row['method'],row['seed'],1,0)]
        with np.load(folder/(row['name']+'.npz')) as z, np.load(folder/(clean['name']+'.npz')) as ref:
            t=z['time']; start=row['events']['push_start']; window=(t>=start)&(t<start+.6)
            delta=z['applied_activity']-z['nominal_activity']
            requested=z['requested_shift'][window]; applied=z['applied_shift'][window]
            valid=np.abs(requested)>1e-5
            phase=z['phase'][window]; swing=np.clip((phase-.7)/.3,0.,1.)
            cosine=np.where(phase<.7,1-2*phase/.7,-1+2*(10*swing**3-15*swing**4+6*swing**5))
            projection=1.5*np.stack([-.03*(1+cosine),.04*cosine],axis=-1)
            activity=z['nominal_activity'][window]
            lower=np.maximum(-.15,-activity); upper=np.minimum(.15,1-activity)
            reachable_min=np.sum(np.where(projection>=0,projection*lower,projection*upper),axis=-1)
            reachable_max=np.sum(np.where(projection>=0,projection*upper,projection*lower),axis=-1)
            reachable=np.clip(requested,reachable_min,reachable_max)
            dv=z['body'][:,:2]-ref['body'][:,:2]
            world_dv=np.gradient(z['body'][:,6:8]-ref['body'][:,6:8],.01,axis=0)
            df=z['contact_force']-ref['contact_force']
            item=dict(method=row['method'],seed=row['seed'],source=str(folder),
                saturation_fraction=float(np.mean(np.abs(delta[window])>=.149999)),
                shift_sign_reversals=int(np.sum((requested*applied< -1e-12)&valid)),
                delivered_shift_fraction=float(np.sum(np.abs(applied))/np.sum(np.abs(requested))) if valid.any() else None,
                box_reachable_fraction=float(np.sum(np.abs(reachable))/np.sum(np.abs(requested))) if valid.any() else None,
                avoidable_projection_loss_fraction=float(np.sum(np.abs(reachable-applied))/np.sum(np.abs(requested))) if valid.any() else None,
                per_leg=dict(contact_change_s=(np.sum(z['contact'][window]-ref['contact'][window],axis=0)*.01).tolist(),
                    paired_contact_disagreement=np.mean(z['contact'][window]!=ref['contact'][window],axis=0).tolist(),
                    planned_contact_mismatch=np.mean(z['contact'][window]!=(z['phase'][window]<.7),axis=0).tolist(),
                    world_displacement_delta_m=(z['world_feet'][window][-1,:,0]-ref['world_feet'][window][-1,:,0]).tolist(),
                    paired_shift_mm=(np.mean(z['applied_shift'][window]-ref['applied_shift'][window],axis=0)*1000).tolist()),
                windows=[])
            for lo,hi in ((0.,.1),(.1,.4),(.4,1.)):
                use=(t>=start+lo)&(t<start+hi)
                item['windows'].append(dict(interval_s=[lo,hi],
                    contact_impulse_delta_ns=(np.sum(df[use,:,0],axis=0)*.01).tolist(),
                    root_velocity_alignment_j=(np.sum(df[use,:,:2]*world_dv[use,None,:],axis=(0,2))*.01).tolist(),
                    body_velocity_delta_m_s=np.mean(dv[use],axis=0).tolist(),
                    pitch_delta_rad=float(np.mean(z['body'][use,3]-ref['body'][use,3]))))
            output.append(item)
    return output


def plot_diagnosis(folder,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=json.loads((folder/'episodes.json').read_text())
    row=next(r for r in rows if r['method']=='dynamic' and r['scenario']=='B' and r['active'] and r['disturbed'])
    clean=next(r for r in rows if r['method']=='dynamic' and r['scenario']=='B' and r['seed']==row['seed'] and r['active'] and not r['disturbed'])
    with np.load(folder/(row['name']+'.npz')) as z,np.load(folder/(clean['name']+'.npz')) as baseline:
        t=z['time']-row['events']['push_start']; use=(t>=-.1)&(t<.8)
        fig,axes=plt.subplots(2,2,figsize=(12,6))
        for leg,name in enumerate(('FL','RL','FR','RR')):
            line,=axes[0,0].plot(t[use],1000*z['requested_shift'][use,leg],label=name+' requested')
            axes[0,0].plot(t[use],1000*z['applied_shift'][use,leg],'--',color=line.get_color())
            axes[0,1].plot(t[use],z['contact_force'][use,leg,0]-baseline['contact_force'][use,leg,0],label=name)
            axes[1,0].step(t[use],z['contact'][use,leg]+leg*1.3,label=name)
        axes[1,1].plot(t[use],z['body'][use,0]-baseline['body'][use,0],label='vx difference (m/s)')
        axes[1,1].plot(t[use],z['body'][use,3]-baseline['body'][use,3],label='pitch difference (rad)')
        titles=('Requested / applied fore-aft shift (mm; dashed: applied)', 'Paired horizontal ground reaction (N)',
                'Actual contact by leg (offset for visibility)', 'Paired body response')
        for ax,title in zip(axes.flat,titles):
            ax.set_title(title);ax.set_xlabel('Time from force onset (s)');ax.grid(alpha=.2);ax.legend(fontsize=7)
            ax.axvspan(0.,.1,alpha=.08,color='orange')
        fig.tight_layout();fig.savefig(out/'mechanism.png',dpi=150);plt.close(fig)


def nondominated(values):
    """Minimize each physical metric separately; no weighted scalar score."""
    values=np.asarray(values)
    return [i for i,value in enumerate(values)
            if not any(np.all(other<=value) and np.any(other<value) for other in values)]


def tradeoffs(folders):
    groups={}
    for folder in folders:
        for row in json.loads((folder/'episodes.json').read_text(encoding='utf-8')):
            if row['scenario']!='B':
                continue
            groups.setdefault((row['method'],row['parameter_set']),[]).append(row)
    points=[]
    for (method,label),rows in groups.items():
        if not all(r['upright'] for r in rows):
            continue
        active=[r for r in rows if r['active']]
        pushed=[r for r in rows if r['disturbed']]
        points.append(dict(method=method,label=label,parameters=rows[0]['parameters'],
            coordination=rows[0].get('coordination'),episodes=len(rows),
            action_mm=1000*float(np.mean([r['action_foot_rmse_m'] for r in active])),
            response_mm=1000*float(np.mean([r['action_response_rmse_m'] for r in rows if r.get('action_response_rmse_m') is not None])),
            body_area_m=float(np.mean([r['paired_speed_area_m'] for r in pushed])),
            tilt_rad=float(max(r['max_tilt_rad'] for r in rows)),
            speed_mae=float(np.mean([r['speed_mae'] for r in rows]))))
    for method in dict.fromkeys(r['method'] for r in points):
        group=[r for r in points if r['method']==method]
        frontier=nondominated([[r['action_mm'],r['body_area_m'],r['tilt_rad']] for r in group])
        for i,row in enumerate(group): row['pareto']=i in frontier
    return points


def plot_tradeoffs(points,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    reference=next(r for r in points if r['method']=='base' and r['coordination']['body_gain']==0.)
    for method in dict.fromkeys(r['method'] for r in points):
        group=[r for r in points if r['method']==method]
        front=nondominated([[r['action_mm'],r['body_area_m']] for r in group])
        front=sorted((group[i] for i in front),key=lambda r:r['body_area_m'])
        line,=axes[0].step([r['body_area_m'] for r in front],[r['action_mm'] for r in front],where='post',marker='o',ms=4,label=method)
        color=line.get_color()
        axes[0].scatter([r['body_area_m'] for r in group],[r['action_mm'] for r in group],s=13,alpha=.25,color=color)
        stable=[r for r in group if r['tilt_rad']<=reference['tilt_rad']]
        if stable:
            ids=nondominated([[r['action_mm'],r['body_area_m']] for r in stable])
            stable_front=sorted((stable[i] for i in ids),key=lambda r:r['body_area_m'])
            axes[1].step([r['body_area_m'] for r in stable_front],[r['action_mm'] for r in stable_front],where='post',marker='o',ms=4,color=color,label=method)
            axes[1].scatter([r['body_area_m'] for r in stable],[r['action_mm'] for r in stable],s=13,alpha=.25,color=color)
    axes[0].set_xlabel('Paired body velocity disturbance integral (m)')
    axes[1].set_xlabel('Paired body velocity disturbance integral (m)')
    for ax in axes:
        ax.set_ylabel('Active-leg tracking RMSE (mm)');ax.grid(alpha=.2)
        ax.axvline(reference['body_area_m'],color='black',ls=':',lw=.8)
    axes[0].legend(fontsize=8)
    axes[0].set_title('2-D Pareto projection: lower and left is better')
    axes[1].set_title(f'Common tilt cap: base maximum {reference["tilt_rad"]:.5f} rad')
    fig.tight_layout();fig.savefig(out/'pareto.png',dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',nargs='+',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--pareto',action='store_true')
    args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    if args.pareto:
        points=tradeoffs(args.folders);save_json(args.out/'pareto.json',points);plot_tradeoffs(points,args.out)
        for method in dict.fromkeys(r['method'] for r in points):
            group=[r for r in points if r['method']==method]
            print(method,'candidates',len(group),'3D frontier',[r['label'] for r in group if r['pareto']])
        return
    result=[r for folder in args.folders for r in diagnose(folder)]
    save_json(args.out/'diagnosis.json',result)
    plot_diagnosis(args.folders[0],args.out)
    for r in result:
        print(r['method'],'saturation',round(r['saturation_fraction'],3),'delivered',r['delivered_shift_fraction'],
              'contact_ms',np.round(np.array(r['per_leg']['contact_change_s'])*1000),
              'late_leg_impulses',np.round(r['windows'][2]['contact_impulse_delta_ns'],3))


if __name__=='__main__':
    main()
