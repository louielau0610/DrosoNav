"""One section-8 local check; synthetic observation, never a navigation trial."""
import ast
import json
import math
from pathlib import Path
import types
import numpy as np
from fusion.models import ROOT, Ours, MECHANISM_PROFILES, neural_resource_name

def main():
    changed=['fusion/models.py','fusion/gazebo_acceptance.py',
        'ros2_ws/src/malecns_control/malecns_control/fly_brain_node.py']
    for path in changed:
        ast.parse((ROOT/path).read_text(encoding='utf-8'))
    for path in (ROOT/'analysis').glob('mechanism_*.py'):
        ast.parse(path.read_text(encoding='utf-8'))
    for stage,profile in zip(('C','T','N'),MECHANISM_PROFILES):
        manifest=json.loads((ROOT/f'profiles/experiments/nav_mechanism_v1/{stage}.json').read_text())
        assert [t['task_id'] for t in manifest['tasks']]==[f'{s}_Q{q}_normal' for s in ('M0','M3') for q in range(3)]
        assert all(t['profile']==profile for t in manifest['trials'])
        assert neural_resource_name(profile)=='original'
    old_path=ROOT/'results/nav_structure_v1/p1s_maps_20261026/source'/changed[2]
    tree=ast.parse(old_path.read_text(encoding='utf-8'))
    old=next(f for c in tree.body if isinstance(c,ast.ClassDef) and c.name=='FlyBrain'
             for f in c.body if isinstance(f,ast.FunctionDef) and f.name=='_control_body_impl')
    from fusion import controller_model
    import malecns_control.fly_brain_node as module
    namespace=dict(vars(module));exec(compile(ast.Module(body=[old],type_ignores=[]),str(old_path),'exec'),namespace)
    before=Ours(neural=True);after=Ours(neural=True)
    before.brain._control_body_impl=types.MethodType(namespace['_control_body_impl'],before.brain)
    angles=np.linspace(-135,135,61);ranges=np.full(61,3.5);ranges[np.abs(angles-15)<25]=1.0
    frame=types.SimpleNamespace(stamp=1.,measured_twist=(.05,0.),odom_stamp=1.,scan_stamp=1.,
        planned_missing=None,range_min=.12,range_max=3.5)
    def call(model):
        model.observe(frame)
        return model.command(ranges,angles,(0.,0.,.1),(2.5,.08))
    old_command,old_control=call(before);new_command,new_control=call(after)
    assert old_command==new_command
    assert all(new_control[k]==v for k,v in old_control.items())
    assert new_control['model_time_per_tick']==.1
    b=after.brain;b.P['mechanism_intervention']='C'
    _,control=call(after);m=control['mechanism']
    assert m['steer_used']==float(np.clip(2*math.sin(m['desired']-m['heading']),-1,1))
    assert b.last_primary_turn==m['steer_used']
    assert control['model_time_per_tick']==.1
    # Execute only the actual vector-composition block on one representative state.
    current=ast.parse((ROOT/changed[2]).read_text(encoding='utf-8'))
    method=next(f for c in current.body if isinstance(c,ast.ClassDef) and c.name=='FlyBrain'
                for f in c.body if isinstance(f,ast.FunctionDef) and f.name=='_control_body_impl')
    start=next(i for i,f in enumerate(method.body) if isinstance(f,ast.Assign) and ast.unparse(f.targets[0])=='combined')
    block=ast.Module(body=method.body[start:start+5],type_ignores=[])
    # combined, two diagnostic initializers, fallback, continuous tangent.
    code=compile(block,'actual_vector_block','exec')
    fake=types.SimpleNamespace(heading=.1,turn_side=0.,ablation_mode='direct',guide=None,P={'mechanism_intervention':'off'})
    context=dict(np=np,math=math,self=fake,gvec=np.array([1.,0.]),wo=.4,rep_world=np.array([-1.,.2]),
        ob=.3,front=.7,visual_alignment=.8)
    off=dict(context);exec(code,off)
    fake.P['mechanism_intervention']='T';removed=dict(context);exec(code,removed)
    tangent=.1+.3-math.pi/2
    assert np.allclose(off['combined']-removed['combined'],.65*.7*.8*np.array([math.cos(tangent),math.sin(tangent)]))
    assert removed['continuous_tangent_norm']==0 and not removed['cancellation_fallback']
    b.P['mechanism_intervention']='N'
    b.turn_side=.7;b.stuck_t=.5;b.detour_t=.8;b.detour=.4;b.last_primary_turn=.2;b.w_filt=.1
    events=[];snapshots=[]
    networks=[('main',b.net),('paired',b.primary_reference),('no_visual',b.no_visual_net)]
    for role,network in networks:
        reset=network.reset;step=network.step
        def record_reset(reset=reset,role=role,network=network):
            events.append(('reset',role))
            snapshots.append((b.turn_side,b.stuck_t,b.detour_t,b.detour,b.last_primary_turn,b.w_filt,b.pi_goal.copy(),b.prev_prox.copy()))
            reset()
            assert np.all(network.r==0) and np.all(network.a==0) and np.all(network.I_readout==0)
            assert np.all(network.v==network.V_REST) and np.all(network.v_observer==network.V_REST)
        def record_step(ext=None,n=1,step=step,role=role):
            events.append(('step',role));return step(ext,n=n)
        network.reset=record_reset;network.step=record_step
    _,control=call(after)
    assert events==[('reset',r) for r,_ in networks]+[('step',r) for r,_ in networks]*2
    assert all(s[:6]==(.7,.5,.8,.4,.2,.1) for s in snapshots)
    assert all(np.array_equal(s[6],b.pi_goal) for s in snapshots)
    assert control['mechanism']['neural_reset_count']==1 and control['model_time_per_tick']==.1
    assert Path(b.P['primary_turn_artifact']).name=='original_runtime.npz'
    record=dict(scope='Section 8 only; one synthetic observation/state, not a navigation trial',
        default_matches_frozen_method=True,C_formula_and_cache=True,T_only_continuous_vector_removed=True,
        N_reset_before_sense_only=True,N_peripheral_state_preserved=True,two_stages_main_model_s=.1,
        network_calls=events,manifest_tasks=6,core_planned=18,launches=0,
        reference_source=str(old_path.relative_to(ROOT)))
    out=ROOT/'results/nav_mechanism_v1';out.mkdir(parents=True,exist_ok=True)
    (out/'local_check.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    before.close();after.close();print(json.dumps(record))

if __name__=='__main__':main()
