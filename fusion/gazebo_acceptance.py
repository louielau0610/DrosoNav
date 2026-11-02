"""Serial fresh-process service/gate/Gazebo trials, including P0/P1 manifests."""
from pathlib import Path
import argparse, json, os, shutil, signal, subprocess, sys, time
import xml.etree.ElementTree as ET
from .models import ROOT, neural_resource_name
from .dwa import PRESETS, PARAMETERS
from .core import Limits
from dataclasses import asdict, replace

def write_json(path, value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')

def prepare_assets(assets, tasks, plugin):
    """Save explicit cylinder/box worlds; no truth geometry is sent to models."""
    assets.mkdir()
    old=ROOT/'experiments/frozen_v9/assets'
    model=ET.parse(old/'model.sdf')
    for link in model.getroot().iter('link'):
        for sensor in list(link.findall('sensor')):
            if sensor.get('type')=='camera':link.remove(sensor)
            elif sensor.get('name')=='lds':sensor.find('update_rate').text='20'
    model.write(assets/'model.sdf')
    for task in tasks:
        world=ET.parse(old/'single.sdf');w=world.getroot().find('world')
        w.find('physics/real_time_factor').text='1'
        for m in list(w.findall('model')):
            if m.get('name','').startswith('obstacle_'):w.remove(m)
        for pp in w.findall('plugin'):
            if pp.get('name')=='ContactAudit':pp.set('filename',str(old/'libcontact_audit.so'))
        ET.SubElement(w,'plugin',filename=str(plugin),name='CommandWatchdog')
        for i,obstacle in enumerate(task['obstacles']):
            x,y=obstacle['xy'];m=ET.SubElement(w,'model',name='obstacle_'+str(i))
            ET.SubElement(m,'static').text='true';ET.SubElement(m,'pose').text=f'{x} {y} .5 0 0 0'
            link=ET.SubElement(m,'link',name='obstacle_link')
            for tag in ['collision','visual']:
                geom=ET.SubElement(ET.SubElement(link,tag,name=tag),'geometry')
                if obstacle['kind']=='cylinder':
                    shape=ET.SubElement(geom,'cylinder');ET.SubElement(shape,'radius').text=str(obstacle['radius']);ET.SubElement(shape,'length').text='1'
                elif obstacle['kind']=='box':
                    shape=ET.SubElement(geom,'box');ET.SubElement(shape,'size').text=f'{obstacle["size"][0]} {obstacle["size"][1]} 1'
                else:raise ValueError('Unsupported research obstacle')
        world.write(assets/(task['task_id']+'.sdf'))
    bridge=(old/'bridge.yaml').read_text().replace('ros_topic_name: /cmd_vel','ros_topic_name: /fusion/gazebo_cmd_vel').replace('gz_topic_name: /cmd_vel','gz_topic_name: /fusion/leased_twist').replace('ros_topic_name: /scan','ros_topic_name: /raw_scan').replace('ros_topic_name: /odom_world','ros_topic_name: /raw_odom')
    bridge=bridge.replace('ros_topic_name: clock','ros_topic_name: /clock').replace('gz_topic_name: clock','gz_topic_name: /world/malecns/clock').replace('gz_type_name: gz.msgs.Clock','gz_type_name: gz.msgs.Clock\n  qos_profile: CLOCK')
    (assets/'bridge.yaml').write_text(bridge)

def snapshot_source(out):
    """Archive code once, leave frozen graph/readout/calibration resources in place."""
    paths=[p for folder in ['fusion','neural','support','ros2_ws/src','vendor/chen','gazebo']
           for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.cc','.h') and 'build' not in p.parts]
    paths += [ROOT/name for name in ['bootstrap.sh','start.sh','pyproject.toml','requirements.lock','docs/experiment_plan.md','docs/mechanism_experiment_plan.md']]
    paths += list((ROOT/'analysis').glob('mechanism_*.py'))
    paths += [ROOT/'scripts/mechanism.sh']
    for original in paths:
        target=out/'source'/original.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(original,target)
    write_json(out/'source_record.json',dict(source_root=str(ROOT),snapshot='source',files=[str(p.relative_to(ROOT)) for p in paths],
                                           resource_sources=['connectome/malecns_subgraph.json','experiments/frozen_v9/signal_checks','profiles/sim_calibration.json'],
                                           resources_copied=False))
    return paths

def legacy_manifest(args):
    posts={'empty':[],'offset':[(1.2,.4,.25)],'corridor':[(.8,.45,.15),(.8,-.45,.15),(1.6,.45,.15),(1.6,-.45,.15)],'dead_end':[(1.,y,.21) for y in [-.8,-.4,0,.4,.8]]}
    tasks=[];trials=[]
    def add(scene,seed,profiles,fault='none'):
        key=f'{scene}_{seed}_{fault}'
        if not any(t['task_id']==key for t in tasks):
            tasks.append(dict(task_id=key,scene=scene,instance='legacy',spawn_xy_yaw=[0.,0.,0.],goal_xy=[2.5,0.],
                              horizon_s=args.horizon,arrival_hold_s=args.arrival_hold,sim_seed=seed,perturbation=dict(kind='none'),
                              obstacles=[dict(kind='cylinder',xy=[x,y],radius=r) for x,y,r in posts[scene]]))
        trials.extend(dict(task_id=key,profile=profile,fault=fault,dwa_preset='balanced',graph_seed=0 if profile=='ours_neural_v9' else None) for profile in profiles)
    if not args.fault_only:
        for scene in (args.scenes[:1] if args.pilot else args.scenes):
            for seed in (args.seeds[:1] if args.pilot else args.seeds):add(scene,seed,args.profiles)
    if not args.pilot and not args.omit_faults:
        for fault in args.faults:add('empty',42003,['ours_neural_v9'],fault)
        if not args.fault_only:add('dead_end',42004,['ours_neural_v9'])
    return dict(schema=1,batch_id='legacy_acceptance',stage='legacy',tasks=tasks,trials=trials)

def prepare_planner(assets, tasks, margin):
    """Legacy known-map condition only; experiment manifests always remain map-free."""
    import numpy as np
    for task in tasks:
        resolution=.05;origin=np.array([-.8,-2.5]);yy,xx=np.mgrid[0:100,0:88]
        x=origin[0]+(xx+.5)*resolution;y=origin[1]+(yy+.5)*resolution;grid=np.zeros_like(xx,bool)
        grid[[0,-1],:]=True;grid[:,[0,-1]]=True
        for obstacle in task['obstacles']:
            ox,oy=obstacle['xy'];grid|=(x-ox)**2+(y-oy)**2<=(obstacle['radius']+.5*resolution)**2
        key=task['task_id'];np.save(assets/(key+'_grid.npy'),grid)
        write_json(assets/(key+'_map.json'),dict(schema=2,frame_id='odom',world=key+'.sdf',grid=key+'_grid.npy',
                                               robot_radius_m=.235,margin_m=margin,resolution_m=resolution,origin_xy=origin.tolist()))

def run_trial(out, assets, item, task, args, index):
    tag=f'{index:03d}_{task["task_id"]}_{item["profile"]}_{item["dwa_preset"]}'
    env=os.environ.copy();env.update(ROS_DOMAIN_ID=str(args.ros_domain_id),GZ_PARTITION='fusion_'+tag,GZ_IP='127.0.0.1',QT_QPA_PLATFORM='offscreen',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONPATH=str(ROOT)+':'+env.get('PYTHONPATH',''))
    if args.gui:env.pop('QT_QPA_PLATFORM',None)
    cfg=out/(tag+'_config.json')
    config=dict(profile=item['profile'],mode='gazebo',scan_frame='base_scan',odom_topic='/odom_world',compute_deadline_s=.045,
                dwa_preset=item['dwa_preset'],planned_scan_availability=task['perturbation']['kind']=='sector_missing',
                planner_bundle=str(assets/(task['task_id']+'_map.json')) if args.planner else '')
    write_json(cfg,config);task_path=out/(tag+'_task.json');write_json(task_path,task)
    procs=[];logs=[];error=None;fault=item.get('fault','none')
    def launch(command,name):
        stream=(out/(tag+'_'+name+'.log')).open('w');logs.append(stream)
        process=subprocess.Popen(command,env=env,stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT,start_new_session=True)
        procs.append(process);return process
    def cmd(command,timeout=35):return subprocess.run(command,env=env,capture_output=True,text=True,timeout=timeout)
    try:
        print('START',tag,flush=True)
        gate=launch([sys.executable,'-m','fusion.service','--config',str(cfg),'--role','gate','--ros-args','-p','use_sim_time:=true'],'gate')
        controller=launch([sys.executable,'-m','fusion.service','--config',str(cfg),'--role','controller','--ros-args','-p','use_sim_time:=true'],'controller')
        pids=out/(tag+'_pids.json');write_json(pids,dict(gate=gate.pid,controller=controller.pid))
        gz=launch(['gz','sim','-s','-r','--headless-rendering',str(assets/(task['task_id']+'.sdf')),'--seed',str(task['sim_seed'])]+(['-v','4'] if args.verbose else []),'gazebo')
        deadline=time.monotonic()+35
        while '/world/malecns/create' not in cmd(['gz','service','-l'],5).stdout:
            if gz.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Gazebo startup failed')
            time.sleep(.3)
        if args.gui:launch(['gz','sim','-g'],'gui')
        bridge=launch(['ros2','run','ros_gz_bridge','parameter_bridge','--ros-args','-p','config_file:='+str(assets/'bridge.yaml')],'bridge')
        x,y,yaw=task['spawn_xy_yaw']
        spawn=cmd(['ros2','run','ros_gz_sim','create','-world','malecns','-file',str(assets/'model.sdf'),'-name','car4wd','-x',str(x),'-y',str(y),'-z','.05','-Y',str(yaw)])
        (out/(tag+'_spawn.log')).write_text(spawn.stdout+spawn.stderr)
        if spawn.returncode:raise RuntimeError('Spawn failed')
        observer=launch([sys.executable,'-m','fusion.acceptance_observer','--out',str(out/tag),'--task',str(task_path),'--fault',fault,'--pids',str(pids)],'observer')
        deadline=time.monotonic()+max(130,task['horizon_s']*2+45+task['arrival_hold_s']*3)
        while observer.poll() is None:
            if time.monotonic()>deadline:raise RuntimeError('Observer deadline exceeded')
            if gz.poll() is not None or bridge.poll() is not None:raise RuntimeError('Simulator/bridge exited')
            if fault=='none' and (controller.poll() is not None or gate.poll() is not None):raise RuntimeError('Service process exited before trial completed')
            time.sleep(.05)
        if observer.returncode:raise RuntimeError('Observer failed')
    except Exception as exc:error=repr(exc)
    finally:
        for process in reversed(procs):
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGCONT);os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=4)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
        for stream in logs:stream.close()
    path=out/tag/'result.json'
    row=json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(trial_valid=False,success=0,failure_reason='infrastructure_failure')
    row.update(item,batch_id=args.batch_id,scene=task['scene'],perturbation_condition=task['perturbation']['kind'],sim_seed=task['sim_seed'],driver_error=error,resolved_config=config)
    row['trial_valid']=row['trial_valid'] and error is None
    if not row['trial_valid']:row.update(success=0,failure_reason='infrastructure_failure')
    print('DONE',tag,row.get('status'),row['trial_valid'],error,flush=True)
    return row

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True);parser.add_argument('--manifest');parser.add_argument('--dwa-selection')
    parser.add_argument('--ros-domain-id',type=int,default=230,help='ROS communication domain; default unchanged')
    parser.add_argument('--pilot',action='store_true');parser.add_argument('--gui',action='store_true')
    parser.add_argument('--verbose',action='store_true',help='Capture Gazebo startup diagnostics after an observed infrastructure failure')
    parser.add_argument('--profiles',nargs='+',default=['ours_analytic_csr','ours_neural_v9','chen_native'])
    parser.add_argument('--scenes',nargs='+',choices=['empty','offset','corridor','dead_end'],default=['empty','offset','corridor'])
    parser.add_argument('--seeds',nargs='+',type=int,default=[42001,42002]);parser.add_argument('--omit-faults',action='store_true')
    parser.add_argument('--planner',action='store_true');parser.add_argument('--planner-margin',type=float,default=.03)
    parser.add_argument('--horizon',type=float,default=45.);parser.add_argument('--arrival-hold',type=float,default=0.)
    parser.add_argument('--fault-only',action='store_true');parser.add_argument('--faults',nargs='+',default=['controller_stop','controller_kill','gate_kill','scan_loss','odom_loss'])
    args=parser.parse_args()
    manifest=json.loads(Path(args.manifest).read_text(encoding='utf-8')) if args.manifest else legacy_manifest(args)
    if args.manifest and (args.pilot or args.planner or args.fault_only):raise ValueError('Research manifests use the complete saved schedule, without pilot/planner/fault modes')
    selection=json.loads(Path(args.dwa_selection).read_text(encoding='utf-8')) if args.dwa_selection else None
    if manifest['stage']=='p1' and selection is None:raise ValueError('P1 requires the DWA selection from the 12 P0 development trials')
    for item in manifest['trials']:
        item['dwa_preset']=item.get('dwa_preset') or (selection['preset'] if selection else 'balanced')
    plugin=ROOT/'gazebo/command_watchdog/build/libcommand_watchdog.so'
    if not plugin.exists() or not (ROOT/'experiments/frozen_v9/assets/libcontact_audit.so').exists():raise RuntimeError('Build the Jazzy/Harmonic watchdog and contact plugins first')
    if args.gui and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):raise RuntimeError('--gui requires a desktop display')
    out=Path(args.out).resolve();out.mkdir(exist_ok=False,parents=True);assets=out/'assets'
    prepare_assets(assets,manifest['tasks'],plugin)
    if args.planner:prepare_planner(assets,manifest['tasks'],args.planner_margin)
    args.batch_id=manifest['batch_id']
    from .deployment import validate
    calibration=validate(ROOT/'profiles/sim_calibration.json',ROOT/'experiments/frozen_v9/assets/model.sdf')
    limits=replace(Limits(),stop_distance=max(Limits().stop_distance,calibration['conservative_stop_distance_m']))
    resources={}
    for profile in {trial['profile'] for trial in manifest['trials']}:
        if profile.startswith('ours_'):
            name=neural_resource_name(profile)
            resources[profile]=dict(graph='connectome/malecns_subgraph.json',readout=f'experiments/frozen_v9/signal_checks/{name}_runtime.npz' if name else None)
        else:resources[profile]=dict(readout=None)
    write_json(out/'protocol.json',dict(manifest=manifest,dwa_selection=selection,dwa_parameters=PARAMETERS,dwa_presets=PRESETS,
                                       model_resources=resources,calibration_file='profiles/sim_calibration.json',resolved_limits=asdict(limits),
                                       rtf=1,lidar_hz=20,period_s=.05,compute_deadline_s=.045,
                                       gate_timeout_s=.15,sensor_freshness_s=.3,clock_bridge=dict(source='/world/malecns/clock',destination='/clock',qos='CLOCK'),
                                       source='actual fusion.service and gate',online_learning=False,gui=args.gui,planner=args.planner,gazebo_verbose=args.verbose,
                                       ros_domain_id=args.ros_domain_id))
    sources=snapshot_source(out);rows=[];by_id={t['task_id']:t for t in manifest['tasks']}
    for i,item in enumerate(manifest['trials']):
        if manifest['stage'].startswith('mechanism_'):
            ledger_path=out.parent/'attempts.json'
            attempts=json.loads(ledger_path.read_text()) if ledger_path.exists() else []
            if len(attempts)>=26:raise RuntimeError('Mechanism launch limit of 26 reached')
            attempts.append(dict(number=len(attempts)+1,batch=str(out.relative_to(ROOT)),
                index=i,task_id=item['task_id'],profile=item['profile'],state='launched'))
            write_json(ledger_path,attempts)
        row=run_trial(out,assets,item,by_id[item['task_id']],args,i);rows.append(row);write_json(out/'summary.json',rows)
        if manifest['stage'].startswith('mechanism_'):
            attempts[-1].update(state='finished',trial_valid=row['trial_valid'],success=row['success'],
                failure_reason=row['failure_reason'],driver_error=row['driver_error'])
            write_json(ledger_path,attempts)
            if len(rows)==3 and all(r['scene']=='M0' and r['trial_valid'] and not r['success'] for r in rows):
                break
        # Infrastructure must be repaired before the missing trial is rerun.
        if not row['trial_valid'] or (args.pilot and not row.get('reached')):break
    unchanged=all(p.read_bytes()==(out/'source'/p.relative_to(ROOT)).read_bytes() for p in sources)
    write_json(out/'complete.json',dict(attempts=len(rows),planned=len(manifest['trials']),valid=sum(r['trial_valid'] for r in rows),
                                       successes=sum(r.get('success',0) for r in rows),source_unchanged=unchanged,
                                       batch_complete=len(rows)==len(manifest['trials']) and all(r['trial_valid'] for r in rows) and unchanged))
    if not unchanged:raise RuntimeError('Source changed during batch; keep results under this separate version')

if __name__=='__main__':main()
