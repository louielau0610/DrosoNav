"""E0 stages: implement/develop, freeze recipe, matched train, independent confirm."""
import argparse
import copy
import importlib
import json
import os
from pathlib import Path
import time
import zipfile
import numpy as np
from .e0_config import METHODS, CORE_METHODS
from .e0_world import NumpyPolicy, worlds, rollout
from .control import Go2Plant, ReferencePolicy
from .e0_workers import save

HERE=Path(__file__).parent
DEV_SEEDS=[1101,1102]
FORMAL_SEEDS=[1301,1302,1303,1304,1305]


def source_archive(out, name='source.zip'):
    with zipfile.ZipFile(out/name,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(HERE.glob('e0_*.py')):z.write(p,p.name)
        for p in (HERE/'control.py',HERE.parent/'policy.py'):
            z.write(p,p.name)


def initialize(out):
    out.mkdir(parents=True,exist_ok=False)
    recipe=dict(date='2026-11-03',scope='E0 only; original primitive, observations, original coordinate networks and low level unchanged',
        core_methods=CORE_METHODS,development_seeds=DEV_SEEDS,formal_seeds=FORMAL_SEEDS,
        development_updates=600,development_rounds=32,supervised_updates=1200,
        proposed_formal_rounds=128,es_directions=4,es_worlds_per_candidate=2,
        sequence_burn_seconds=.4,sequence_learning_seconds=.6,sequence_batch_per_seed=32,
        comparison='The old supervision recipe is paired under common NEW data, task losses and physical budgets, not a literal replication of all historical conditions.',
        no_P_reward=True,no_new_observations=True,no_TER=True,confirmation_generated=False)
    save(out/'protocol.json',recipe)
    for label,seed,count,devseed,devcount in (('development',741101,20,741201,8),('formal',742101,40,742201,10)):
        dest=out/label;dest.mkdir()
        save(dest/'train_worlds.json',worlds(seed,count,training=True))
        save(dest/'dev_worlds.json',worlds(devseed,devcount,training=False))
    source_archive(out)
    print('Created E0 protocol and separate training/development worlds; no confirmation worlds generated.',flush=True)


def preflight(out):
    import torch
    from .run import episode
    from .e0_models import model_for, reset_model, training_loss, tensor_data, weights_numpy
    torch.set_num_threads(1)
    rng=np.random.default_rng(740011);max_difference=0.;parameter_counts={}
    for method in CORE_METHODS:
        model=model_for(method,[1101]);reset_model(model,1,'cpu')
        actor=NumpyPolicy(METHODS[method][0],weights_numpy(model.single_weights(0)))
        parameter_counts[method]=sum(p.numel() for p in model.parameters())
        with torch.no_grad():
            for _ in range(20):
                obs=(rng.normal(size=(1,7)).astype(np.float32),rng.normal(size=(1,4,5)).astype(np.float32))
                model(tuple(torch.tensor(x) for x in obs));actual=actor(obs)
                max_difference=max(max_difference,float(np.max(abs(actual-model.activity.numpy()[0]))))
    assert max_difference<3e-7
    c=dict(id='preflight',base_id='preflight',family='combined',phase0=.27,initial_speed=.16,
           events=[dict(time=1.6,speed=.22),dict(time=2.2,heading=.5)],settings=dict(motor_tau=.008,friction=.8),changes=[])
    p1=Go2Plant();p2=Go2Plant()
    episode(ReferencePolicy(),duration=6.4,phase0=.27,profile=dict(angle=.5,speed=.22,heading_time=2.2,speed_time=1.6),plant=p1)
    metric,trace=rollout(ReferencePolicy(),c,plant=p2,collect=True)
    physical_difference=float(np.max(abs(p1.data.qpos-p2.data.qpos)))
    assert physical_difference<1e-10
    rate=1-np.exp(-.01/.08);f=trace['filtered_before'][0].copy();filter_error=0.
    for i in range(320):
        for _ in range(2):f+=rate*(trace['applied_activity'][i]-f)
        filter_error=max(filter_error,float(np.max(abs(f-trace['filtered_after'][i]))))
    assert filter_error<1e-12
    raw={k:trace[k][None].astype(np.float32) for k in ('global_obs','local_obs','teacher','teacher_history','filtered_before','cosine_pair','ramp','valid')}
    device='cuda' if torch.cuda.is_available() else 'cpu'
    data=tensor_data(raw,device);model=model_for('functional_repaired',[1101],device)
    first=training_loss(model,data,[320],'functional_repaired',1)
    scrambled=dict(data);scrambled['teacher_history']=torch.rand_like(data['teacher_history'])
    second=training_loss(model,scrambled,[320],'functional_repaired',1)
    assert torch.equal(first,second)
    first.sum().backward();assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    # Benchmark actual continuous GPU forward/backward, not a learning claim.
    timings={}
    for method in CORE_METHODS:
        model=model_for(method,[1101,1102],device);tick=time.perf_counter()
        for step in range(1,4):
            model.zero_grad();training_loss(model,data,[320],method,step).sum().backward()
        if device=='cuda':torch.cuda.synchronize()
        timings[method]=(time.perf_counter()-tick)/3
    save(out/'preflight.json',dict(scope='Implementation checks and execution-time measurements; not learning-performance evidence',
        numpy_torch_max_activity_difference=max_difference,original_runner_qpos_difference=physical_difference,
        execution_filter_reconstruction_error=filter_error,self_history_independent_of_teacher_history=True,
        parameter_counts=parameter_counts,device=device,cuda_name=torch.cuda.get_device_name(0) if device=='cuda' else None,
        seconds_per_supervised_update_two_seeds=timings,reference_actual_metric=metric))
    print(json.dumps(dict(parameter_counts=parameter_counts,device=device,timings=timings)),flush=True)


def develop(out,workers,device):
    from .e0_train import collect_reference, supervised, search
    config=json.loads((out/'protocol.json').read_text());dest=out/'development'
    collect_reference(dest,workers)
    supervised(dest,CORE_METHODS,DEV_SEEDS,config['development_updates'],workers,device)
    search(dest,CORE_METHODS,DEV_SEEDS,config['development_rounds'],config['development_updates'],workers)
    # This gate is based only on development and does not generate test worlds.
    import pandas as pd
    costs={}
    for method in CORE_METHODS:
        costs[method]=[json.loads((dest/'models'/method/str(s)/'complete.json').read_text())['best_dev_cost'] for s in DEV_SEEDS]
    benefit=float(np.mean(costs['functional_original'])-np.mean(costs['functional_repaired']))
    save(out/'development_decision.json',dict(costs=costs,functional_repair_development_benefit=benefit,
        formal_rounds=64,formal_updates=1200,include_two_ablations=benefit/np.mean(costs['functional_original'])>=.02,
        explanation='Two-seed development benefit below 2%: prioritize the whole package, double the pilot ES budget, defer causal ablations.'))
    print(json.dumps(dict(development_costs=costs,repair_benefit=benefit)),flush=True)


def formal(out,workers,device):
    from .e0_train import collect_reference, supervised, search, fit_ablations, compute_matched_original
    start=time.perf_counter()
    decision=json.loads((out/'development_decision.json').read_text());dest=out/'formal'
    updates=decision['formal_updates'];rounds=decision['formal_rounds']
    methods=CORE_METHODS.copy()+['functional_compute_matched']
    if decision['include_two_ablations']:methods+=['functional_sequence_labels','functional_forced_history']
    save(out/'recipe_frozen.json',dict(methods=methods,seeds=FORMAL_SEEDS,updates=updates,rounds=rounds,
        history_and_label_ablations=decision['include_two_ablations'],confirmation_not_generated=True))
    resume_at=400 if (dest/'resume_independent_400.json').exists() else 0
    if not resume_at:collect_reference(dest,workers)
    supervised(dest,CORE_METHODS,FORMAL_SEEDS,updates,workers,device,resume_at=resume_at)
    compute_matched_original(dest,FORMAL_SEEDS,updates,device)
    if decision['include_two_ablations']:
        abl=['functional_sequence_labels','functional_forced_history']
        fit_ablations(dest,abl,FORMAL_SEEDS,updates,device)
    search(dest,methods,FORMAL_SEEDS,rounds,updates,workers)
    save(out/'formal_training_complete.json',dict(methods=methods,seeds=FORMAL_SEEDS,updates=updates,rounds=rounds,
        elapsed_wall_seconds=time.perf_counter()-start))
    finalize_training(out,workers,device)


def finalize_training(out,workers,device):
    """Apply prespecified development-only gates before opening confirmation."""
    from .e0_train import search,fit_ablations
    start=time.perf_counter();dest=out/'formal'
    completed=json.loads((out/'formal_training_complete.json').read_text())
    methods=completed['methods'];updates=completed['updates'];rounds=completed['rounds']
    costs={m:np.mean([json.loads((dest/'models'/m/str(s)/'complete.json').read_text())['best_dev_cost'] for s in FORMAL_SEEDS]) for m in CORE_METHODS}
    benefit=1-costs['functional_repaired']/costs['functional_original']
    if 'functional_sequence_labels' not in methods and benefit>=.02:
        abl=['functional_sequence_labels','functional_forced_history']
        fit_ablations(dest,abl,FORMAL_SEEDS,updates,device)
        search(dest,abl,FORMAL_SEEDS,rounds,updates,workers)
        methods+=abl
    import pandas as pd
    tails={}
    for method in ('generic_repaired','generic_ff','generic_gru'):
        pairs=[]
        for seed in FORMAL_SEEDS:
            h=pd.read_csv(dest/'models'/method/str(seed)/'closed_history.csv').set_index('round')
            pairs.append([float(h.loc[rounds-32,'best_dev']),float(h.loc[rounds,'best_dev'])])
        before,after=np.mean(pairs,axis=0);tails[method]=float(1-after/before)
    initial_trigger=max(tails.values())>=.02
    amendment=out/'development_budget_amendment.json'
    judgement=json.loads(amendment.read_text()) if amendment.exists() else {}
    extend=initial_trigger or judgement.get('extend_all_to128',False)
    save(out/'pretest_training_decision.json',dict(development_costs=costs,repair_relative_benefit=benefit,
        targeted_ablations_included='functional_sequence_labels' in methods,
        ordinary_last32_improvement=tails,initial_2percent_rule_triggered=initial_trigger,
        development_budget_judgement=judgement,extend_all_to128=extend,confirmation_not_generated=True))
    if extend:
        search(dest,methods,FORMAL_SEEDS,128,updates,workers,resume_at=rounds)
        rounds=128
    save(out/'recipe_frozen.json',dict(methods=methods,seeds=FORMAL_SEEDS,updates=updates,rounds=rounds,
        history_and_label_ablations='functional_sequence_labels' in methods,confirmation_not_generated=True,
        independent_seed_data=True))
    save(out/'formal_training_complete.json',dict(methods=methods,seeds=FORMAL_SEEDS,updates=updates,rounds=rounds,
        elapsed_wall_seconds=completed['elapsed_wall_seconds']+time.perf_counter()-start))
    source_archive(out,'frozen_source.zip')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['init','preflight','develop','formal','finalize','confirm','analyze','visualize'])
    p.add_argument('output',type=Path);p.add_argument('--workers',type=int,default=10);p.add_argument('--device',default='cuda')
    a=p.parse_args();os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
    import torch
    torch.set_num_threads(1)
    if a.stage=='init':initialize(a.output)
    elif a.stage=='preflight':preflight(a.output)
    elif a.stage=='develop':develop(a.output,a.workers,a.device)
    elif a.stage=='formal':formal(a.output,a.workers,a.device)
    elif a.stage=='finalize':finalize_training(a.output,a.workers,a.device)
    elif a.stage=='confirm':
        from .e0_train import confirm
        config=json.loads((a.output/'formal_training_complete.json').read_text())
        budgets=sorted(set([0,16,config['rounds']//2,config['rounds']]))
        confirm(a.output/'formal',config['methods'],config['seeds'],budgets,a.workers)
        from .e0_analysis import background,feedback_probe
        feedback_probe(a.output,a.workers)
        background(a.output,a.workers)
    elif a.stage=='visualize':
        from .e0_analysis import visualize
        cfg=json.loads((a.output/'formal_training_complete.json').read_text())
        protocol=json.loads((a.output/'analysis_protocol.json').read_text())
        visualize(a.output,protocol['fixed_visualization_case'],cfg['methods'],cfg['seeds'])
    else:
        from .e0_analysis import analyze
        analyze(a.output)


if __name__=='__main__':main()
