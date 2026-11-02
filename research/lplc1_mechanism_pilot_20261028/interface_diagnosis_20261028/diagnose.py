"""Read-only deterministic replay of existing development/calibration geometries."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
from pathlib import Path
import sys, json, math, argparse, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
PILOT = OUT.parent
sys.path.insert(0, str(PILOT/'frozen'))
sys.path.insert(0, str(OUT))
from numba import njit
from environment import observe, advance, actual_clearance, nominal_labels, pack_scene, noise_stream
from observations import update
from controllers import propose
from configuration import parameters

NAMES = ['B0', 'B1', 'B2', 'M', 'A0', 'A1']
SHADOW_NAMES = NAMES + ['M_common', 'A0_common', 'A1_common', 'M_eta0']
TRACE_COLUMNS = ['time','beta','q','dB','raw','z','directional','L','preference',
                 'v','w','executed_v','executed_w','feasible','b0_v','b0_w',
                 'zero_pref_v','zero_pref_w','selected_base_cost','selected_soft_cost',
                 'max_cost_change','cost_change_span','v_step','robot_v','robot_w',
                 'penalty_gain_against_b0','base_cost_gap_against_b0','winner_margin',
                 'no_soft_v','no_soft_w']
SHADOW_COLUMNS = ['raw','z','directional','preference','v','w','max_cost_change',
                  'cost_change_span','feasible','zero_pref_v','zero_pref_w']
PROBE_COLUMNS = ['step','reason','original_v','original_w','b0_v','b0_w',
                 'probe_m_v','probe_m_w','probe_b0_v','probe_b0_w','probe_feasible']


def build_instrumented_planner():
    """Only expose candidate costs and an offline grid-size argument; preserve original selector."""
    source = (PILOT/'frozen/planner.py').read_text(encoding='utf-8')
    source = source.replace('def select(robot, track, preference, weights, parameters):',
                            'def candidate_select(robot, track, preference, weights, parameters, nv=9):')
    source = source.replace('    v0, v1 =', '    table = np.full((nv*11, 10), np.nan)\n    v0, v1 =')
    source = source.replace('range(9)', 'range(nv)').replace('*iv/8', '*iv/(nv-1)')
    source = source.replace('            future = robot.copy()',
        '            idx = iv*11+iw\n            table[idx, :3] = np.array([v, w, 0.])\n            future = robot.copy()')
    source = source.replace('            tie = abs(w)',
        '            soft = weights[4]*max(0., v-preference)**2\n'
        '            table[idx] = np.array([v, w, 1., cost, cost-soft, soft, minimum, goal, heading, clearance_cost])\n'
        '            tie = abs(w)')
    source = source.replace('return best_v, best_w, feasible', 'return best_v, best_w, feasible, table')
    (OUT/'instrumented_planner.py').write_text(source, encoding='utf-8')


@njit
def choose(table, preference, weight, fallback_v):
    best, bv, bw, tie_best, index = math.inf, fallback_v, 0., math.inf, -1
    for j in range(len(table)):
        if table[j, 2] != 1:
            continue
        v, w = table[j, 0], table[j, 1]
        cost = table[j, 4]+weight*max(0., v-preference)**2
        tie = abs(w)+1e-6*(1-v)
        if cost < best-1e-12 or (abs(cost-best) <= 1e-12 and tie < tie_best):
            best, bv, bw, tie_best, index = cost, v, w, tie, j
    return bv, bw, index


@njit
def cost_change(table, pref, baseline, weight):
    lo, hi, mx = math.inf, -math.inf, 0.
    for j in range(len(table)):
        if table[j, 2] == 1:
            delta = weight*(max(0., table[j, 0]-pref)**2-max(0., table[j, 0]-baseline)**2)
            lo, hi, mx = min(lo, delta), max(hi, delta), max(mx, abs(delta))
    return mx, hi-lo if lo < math.inf else 0.


def initialize():
    global replay_kernel
    from instrumented_planner import candidate_select

    @njit
    def kernel(scene, noise, mode, thresholds, widths, coefficients, weights, pars):
        robot = np.array([1.,0.,0.,1.,0.])
        state = np.zeros(16); state[5:8] = -1.; state[10] = -1.
        history = np.zeros((11,3)); history[:,0] = -1.
        trace = np.zeros((500,30)); shadows = np.zeros((500,10,11))
        probes = np.zeros((500,11)); nprobe = 0
        # Save candidate tables only at B0 states where frozen M changes preference.
        candidates = np.zeros((500,99,10)); candidate_steps = np.zeros(500, np.int64); nc = 0
        zs = np.zeros(10); z = 0.; slow = 0; false_slow = 0.; collision = 0.; success = 0.
        safe, danger, weak, nominal_clearance = nominal_labels(scene)
        minimum = math.inf
        for step in range(500):
            now = step*.05
            obs = observe(robot, scene, noise[step], now)
            phi, track, q, looming, beta = update(obs, robot, now, scene[6], state, history, pars)
            pref, nextz, raw = propose(mode, phi, q, beta, looming, z, thresholds[mode], widths[mode], coefficients)
            v,w,feasible,table = candidate_select(robot, track, pref, weights, pars, 9)
            fallback = max(0., robot[3]-.075)
            bv,bw,bi = choose(table, 1-looming, weights[4], fallback)
            zv,zw,zi = choose(table, 0., weights[4], fallback)
            rv,rw,ri = choose(table, pref, weights[4], fallback)
            assert abs(rv-v)<1e-10 and abs(rw-w)<1e-10
            nv,nw,ni = choose(table, 1., 0., fallback)
            mx,span = cost_change(table, pref, 1-looming, weights[4])
            base,soft,gain,gap,margin = math.nan,math.nan,0.,0.,math.nan
            if ri >= 0:
                base,soft = table[ri,4],table[ri,5]
                gap = table[ri,4]-table[bi,4]
                gain = weights[4]*(max(0.,bv-pref)**2-max(0.,v-pref)**2)
                chosen_cost = base+weights[4]*max(0.,v-pref)**2
                margin = math.inf
                for j in range(len(table)):
                    if table[j,2] == 1 and j != ri:
                        margin = min(margin, table[j,4]+weights[4]*max(0.,table[j,0]-pref)**2-chosen_cost)
            directional = max(0.,(z-thresholds[mode])/(1-thresholds[mode])) if mode else 0.
            after = advance(robot,v,w)
            trace[step] = np.array([now,beta,q,phi[1],raw,z,directional,looming,pref,v,w,
                after[3],after[4],feasible,bv,bw,zv,zw,base,soft,mx,span,
                (min(1.,robot[3]+.05)-fallback)/8,robot[3],robot[4],gain,gap,margin,nv,nw])
            if mode == 0:
                for m in range(10):
                    mm = m if m < 6 else (m-3 if m < 9 else 3)
                    eta = thresholds[mm] if m < 6 else (.45 if m < 9 else 0.)
                    p,zz,r = propose(mm,phi,q,beta,looming,zs[m],eta,widths[mm],coefficients)
                    dd = max(0.,(zs[m]-eta)/(1-eta)) if mm else 0.
                    sv,sw,si = choose(table,p,weights[4],fallback)
                    cm,cs = cost_change(table,p,1-looming,weights[4])
                    shadows[step,m] = np.array([r,zs[m],dd,p,sv,sw,cm,cs,feasible,zv,zw])
                    zs[m] = zz
                mp = shadows[step,3,3]
                mv,mw = shadows[step,3,4:6]
                if abs(mp-(1-looming)) > 1e-10:
                    candidates[nc] = table; candidate_steps[nc] = step; nc += 1
                    if abs(mv-bv)<1e-10 and abs(mw-bw)<1e-10:
                        if feasible == 0:
                            uninflated=track.copy(); uninflated[6:9]=0.; uninflated[9]=1.
                            pv,pw,pf,pt = candidate_select(robot,uninflated,mp,weights,pars,9)
                            reason=1.
                        else:
                            pv,pw,pf,pt = candidate_select(robot,track,mp,weights,pars,33)
                            reason=2.
                        pbv,pbw,_ = choose(pt,1-looming,weights[4],fallback)
                        probes[nprobe] = np.array([step,reason,mv,mw,bv,bw,pv,pw,pbv,pbw,pf]); nprobe+=1
            clearance = actual_clearance(robot,after,scene,now)
            minimum=min(minimum,clearance)
            if safe and math.hypot(robot[0]-11,robot[1])>1 and after[3]<.7-1e-9:
                slow+=1
                if slow>=6: false_slow=1.
            else: slow=0
            robot,z=after,nextz
            if clearance<=0: collision=1.; break
            if math.hypot(robot[0]-11,robot[1])<=.3: success=1.; break
        frames=step+1
        metrics=np.array([collision,false_slow,frames*.05 if success else 25.,
                          1.-collision-success,success,minimum,frames,1. if safe else 0.,
                          1. if danger else 0.,nominal_clearance])
        return trace[:frames],shadows[:frames] if mode==0 else shadows[:0],probes[:nprobe],candidates[:nc],candidate_steps[:nc],metrics
    replay_kernel = kernel
    # Compilation is once per worker, outside all scientific timings.
    dummy=np.array([5.,1.,0.,-1.,.25,2.,.03,0.,1.])
    replay_kernel(dummy,np.zeros((501,3)),0,np.zeros(6),np.zeros(6),np.zeros(8),np.ones(6),np.array([.02,.5,1.,.1,.05,2.]))


def task(job):
    split,scene,mirror,condition,work,pars=job
    thresholds=np.array([work['selected'][m]['threshold'] for m in NAMES])
    widths=np.array([work['selected'][m].get('width',0.) for m in NAMES])
    coefficients=np.array(work['selected']['B2']['coefficients'])
    weights=np.array(work['weights'])
    data={}; rows=[]
    for mode,name in enumerate(NAMES):
        trace,shadow,probes,candidates,candidate_steps,metrics=replay_kernel(
            pack_scene(scene,mirror,condition),noise_stream(scene),mode,thresholds,widths,coefficients,weights,pars)
        data[name]=trace
        if mode==0:
            data.update(shadow=shadow,probes=probes,candidates=candidates,candidate_steps=candidate_steps)
        row={'split':split,'base_id':scene['base_id'],'kind':scene['kind'],'mirror':mirror,'condition':condition,'configuration':name}
        row.update(dict(zip(['collision','false_slow','restricted_time','timeout','success','minimum_clearance','steps','nominal_safe','nominal_danger','nominal_clearance'],metrics)))
        rows.append(row)
    filename=f"{split}_{scene['base_id']:03d}_{mirror}_{condition}.npz"
    np.savez_compressed(OUT/'traces'/filename,**data)
    return rows


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--workers',type=int,default=8); args=parser.parse_args()
    build_instrumented_planner()
    work=json.loads((PILOT/'frozen/working_points.json').read_text())
    config=json.loads((PILOT/'frozen/config.json').read_text())
    jobs=[]
    for split in ('development','calibration'):
        for scene in json.loads((PILOT/f'scenes_{split}.json').read_text()):
            for mirror in (0,1):
                for condition in ('C','D'):
                    jobs.append((split,scene,mirror,condition,work,parameters(config)))
    (OUT/'traces').mkdir(exist_ok=True)
    (OUT/'schema.json').write_text(json.dumps({'trace':TRACE_COLUMNS,'shadow':SHADOW_COLUMNS,
        'shadow_models':SHADOW_NAMES,'probes':PROBE_COLUMNS,'candidate_columns':
        ['v','w','feasible','original_total_cost','base_cost','original_soft_cost','minimum_clearance','goal','heading','clearance_cost']},indent=2))
    rows=[]; started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize) as pool:
        for i,result in enumerate(pool.map(task,jobs,chunksize=2),1):
            rows.extend(result)
            if i%60==0: print(f'{i}/{len(jobs)} fixed geometry copies, {time.perf_counter()-started:.1f}s',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'replayed_episodes.csv',index=False)
    (OUT/'execution.json').write_text(json.dumps({'geometry_copies':len(jobs),'closed_loop_episodes':len(rows),
        'seconds':time.perf_counter()-started,'test_data_used':False,'new_threshold_fitting':False},indent=2))


if __name__=='__main__': main()
