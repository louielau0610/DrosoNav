"""Summarize the response-to-action chain; no heldout file is opened."""
from pathlib import Path
import json, itertools
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
PILOT=OUT.parent
NAMES=['B0','B1','B2','M','A0','A1']
EPS=1e-10


def count(mask): return int(np.count_nonzero(mask))


def main():
    schema=json.loads((OUT/'schema.json').read_text())
    work=json.loads((PILOT/'frozen/working_points.json').read_text())
    episodes=pd.read_csv(OUT/'replayed_episodes.csv')
    rows=[]; pairs=[]; trajectories=[]; probes=[]; examples=[]; signatures=[]; windows=[]
    for key,group in episodes.groupby(['split','base_id','mirror','condition'],sort=True):
        split,base,mirror,condition=key
        data=np.load(OUT/'traces'/f'{split}_{base:03d}_{mirror}_{condition}.npz')
        common=dict(split=split,base_id=base,mirror=mirror,condition=condition,kind=group.iloc[0]['kind'])
        b=data['B0']; sh=data['shadow']; L=b[:,7]
        ms=sh[:,3]
        for k in np.flatnonzero(np.abs(ms[:,3]-(1-L))>EPS):
            vmax=min(1.,b[k,23]+.05)
            windows.append({**common,'step':int(k),'feasible':int(ms[k,8]),
                'preference':ms[k,3],'reachable_vmax':vmax,
                'all_reachable_below_preference':vmax<=ms[k,3]+EPS,
                'cost_nonzero':bool(ms[k,6]>EPS)})
        if split=='calibration' and mirror==0 and (base,condition) in [(33,'C'),(10,'D')]:
            readable=pd.DataFrame(b,columns=schema['trace'])
            for m in (3,4,5):
                for j,name in enumerate(schema['shadow']):
                    readable[NAMES[m]+'_'+name]=sh[:,m,j]
            readable.to_csv(OUT/f'example_calibration_{base:03d}_0_{condition}.csv',index=False)
        for j,name in enumerate(schema['shadow_models']):
            s=sh[:,j]; affected=np.abs(s[:,3]-(1-L))>EPS
            actions=(np.abs(s[:,4]-sh[:,0,4])>EPS)|(np.abs(s[:,5]-sh[:,0,5])>EPS)
            nofeas=s[:,8]==0
            maxchanges=(np.abs(s[:,9]-sh[:,0,4])>EPS)|(np.abs(s[:,10]-sh[:,0,5])>EPS)
            rec={**common,'model':name,'steps':len(s),'raw_positive':count(s[:,0]>EPS),
                'directional_positive':count(s[:,2]>EPS),'masked_by_L':count((s[:,2]>EPS)&~affected),
                'preference_diff':count(affected),'candidate_cost_diff':count(s[:,6]>EPS),
                'cost_rank_pressure':count(s[:,7]>EPS),'action_diff':count(actions),
                'v_diff':count(np.abs(s[:,4]-sh[:,0,4])>EPS),
                'w_diff':count(np.abs(s[:,5]-sh[:,0,5])>EPS),
                'pref_no_feasible':count(affected&nofeas),
                'pref_no_cost':count(affected&~nofeas&(s[:,6]<=EPS)),
                'pref_change_action':count(affected&actions),
                'pref_same_action_p0_changes':count(affected&~nofeas&~actions&maxchanges),
                'pref_same_action_p0_same':count(affected&~nofeas&~actions&~maxchanges),
                'max_preference_drop':float(np.max((1-L)-s[:,3])),
                'max_candidate_cost_change':float(np.max(s[:,6]))}
            rows.append(rec)
        for a,c in itertools.combinations([3,4,5],2):
            for offset,label in [(0,'selected'),(3,'common_eta_045')]:
                sa,sc=sh[:,a+offset],sh[:,c+offset]
                pairs.append({**common,'comparison':NAMES[a]+'-'+NAMES[c],'thresholds':label,
                    'steps':len(b),'raw_diff':count(np.abs(sa[:,0]-sc[:,0])>EPS),
                    'state_diff':count(np.abs(sa[:,1]-sc[:,1])>EPS),
                    'preference_diff':count(np.abs(sa[:,3]-sc[:,3])>EPS),
                    'action_diff':count(np.any(np.abs(sa[:,4:6]-sc[:,4:6])>EPS,axis=1))})
        for name in NAMES:
            t=data[name]
            same_state=(np.abs(t[:,9]-t[:,14])>EPS)|(np.abs(t[:,10]-t[:,15])>EPS)
            signatures.append({**common,'model':name,'steps':len(t),
                'own_state_action_vs_b0':count(same_state),
                'own_state_v_vs_b0':count(np.abs(t[:,9]-t[:,14])>EPS),
                'own_state_w_vs_b0':count(np.abs(t[:,10]-t[:,15])>EPS),
                'actuator_v_clipped':count(np.abs(t[:,9]-t[:,11])>EPS),
                'actuator_w_clipped':count(np.abs(t[:,10]-t[:,12])>EPS)})
        for name in NAMES[1:]:
            for ref in (['B0'] if name!='M' else ['B0','B1','B2','A0','A1']):
                a,c=data[name],data[ref]; n=min(len(a),len(c))
                difference=np.any(np.abs(a[:n,9:11]-c[:n,9:11])>EPS,axis=1)
                trajectories.append({**common,'comparison':name+'-'+ref,
                    'different':bool(np.any(difference) or len(a)!=len(c)),
                    'common_steps':n,'different_action_steps':count(difference),
                    'first_difference_time':float(np.flatnonzero(difference)[0]*.05) if np.any(difference) else np.nan,
                    'length_difference':len(a)-len(c),
                    'max_v_difference':float(np.max(np.abs(a[:n,9]-c[:n,9]))),
                    'max_w_difference':float(np.max(np.abs(a[:n,10]-c[:n,10])))})
        pr=data['probes']
        for p in pr:
            probes.append({**common,**dict(zip(schema['probes'],p)),
                'probe_action_diff':bool(abs(p[6]-p[8])>EPS or abs(p[7]-p[9])>EPS)})
        # First chronological selected-M preference difference per existing episode,
        # chosen independent of success/collision; preserve every candidate in NPZ.
        if len(data['candidate_steps']):
            step=int(data['candidate_steps'][0]); tb=data['candidates'][0]; s=sh[step,3]
            for idx,row in enumerate(tb):
                if row[2]!=1: continue
                softM=max(0.,row[0]-s[3])**2*work['weights'][4]
                examples.append({**common,'step':step,'time':step*.05,'candidate':idx,
                    'v':row[0],'w':row[1],'base_cost':row[4],'soft_b0':row[5],
                    'soft_M':softM,'total_b0':row[3],'total_M':row[4]+softM,
                    'preference_b0':1-L[step],'preference_M':s[3],
                    'chosen_b0':bool(abs(row[0]-sh[step,0,4])<EPS and abs(row[1]-sh[step,0,5])<EPS),
                    'chosen_M':bool(abs(row[0]-s[4])<EPS and abs(row[1]-s[5])<EPS)})
    for name,records in [('chain_by_episode',rows),('spatial_pairs_by_episode',pairs),
                         ('trajectory_pairs',trajectories),('own_state_effects',signatures),
                         ('offline_probes',probes),('candidate_cost_examples',examples),
                         ('preference_window_diagnosis',windows)]:
        pd.DataFrame(records).to_csv(OUT/f'{name}.csv',index=False)
    chain=pd.DataFrame(rows)
    additive=[c for c in chain if c not in ['split','base_id','mirror','condition','kind','model'] and not c.startswith('max_')]
    chain.groupby(['split','condition','kind','model'])[additive].sum().to_csv(OUT/'chain_summary.csv')
    pd.DataFrame(pairs).groupby(['split','condition','thresholds','comparison'])[
        ['steps','raw_diff','state_diff','preference_diff','action_diff']].sum().to_csv(OUT/'spatial_pairs_summary.csv')
    # Reproduction check against stored selected calibration and B0 development;
    # compare outcomes/trajectory-derived metrics, not stochastic wall-clock times.
    old=pd.read_csv(PILOT/'calibration/r1/episodes.csv',low_memory=False)
    chosen=[]
    for name in NAMES:
        spec=work['selected'][name]
        chosen.append(old[(old.configuration==name)&np.isclose(old.threshold,spec['threshold'])&
                          np.isclose(old.width,spec.get('width',0.))])
    selected=pd.concat(chosen)
    check_keys=['split','base_id','mirror','condition','configuration']
    dev=pd.read_csv(PILOT/'development/r1/episodes_wc1_ws1.csv')
    originals=pd.concat([selected,dev])
    match=episodes.merge(originals,on=check_keys,suffixes=('_replay','_original'))
    checkcols=['collision','false_slow','restricted_time','timeout','success','minimum_clearance','steps']
    errors={c:float(np.max(np.abs(match[c+'_replay']-match[c+'_original']))) for c in checkcols}
    assert len(match)==3120 and max(errors.values())<1e-9
    (OUT/'reproduction_check.json').write_text(json.dumps({'matched_saved_episodes':len(match),
        'maximum_absolute_differences':errors,'new_development_module_diagnostic_episodes':1200},indent=2))
    # Existing calibration scan, without selecting any new operating point.
    scan=[]
    for key,g in old.groupby(['condition','kind','configuration','threshold','width']):
        safe=g[g.nominal_safe==1]
        scan.append(dict(zip(['condition','kind','configuration','threshold','width'],key))|
            {'episodes':len(g),'collision':g.collision.mean(),
             'false_slow':safe.false_slow.mean() if len(safe) else np.nan,
             'restricted_time':g.restricted_time.mean(),'timeout':g.timeout.mean()})
    pd.DataFrame(scan).to_csv(OUT/'existing_calibration_scan.csv',index=False)
    selected_results=episodes.groupby(['split','kind','condition','configuration']).agg(
        episodes=('collision','size'),collision=('collision','mean'),timeout=('timeout','mean'),
        restricted_time=('restricted_time','mean'),nominal_danger=('nominal_danger','mean'))
    selected_results.to_csv(OUT/'replayed_outcomes.csv')
    print('Reproduction:',len(match),'episodes, max errors',errors)
    print(chain.groupby(['split','condition','model'])[
        ['steps','raw_positive','directional_positive','masked_by_L','preference_diff','candidate_cost_diff','action_diff',
         'pref_no_feasible','pref_no_cost','pref_same_action_p0_changes','pref_same_action_p0_same']].sum().to_string())
    print('Trajectory pairs:',pd.DataFrame(trajectories).groupby(['split','condition','comparison']).different.agg(['sum','size']).to_string())
    if probes:
        print('Probes:',pd.DataFrame(probes).groupby(['split','condition','reason']).agg(
            n=('step','size'),unlocked=('probe_action_diff','sum'),feasible=('probe_feasible',lambda x:sum(x>0))).to_string())


if __name__=='__main__': main()
