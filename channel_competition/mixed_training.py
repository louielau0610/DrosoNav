"""Mixed-scene PPO resets from explicit environments and safe encounter states.

Physical records supply only environment initial conditions and case weights.
Every policy action, intention and PPO sample is collected afresh.
"""
import json
from pathlib import Path

import numpy as np
import torch

from channel_competition.bio_training import sample_world
from common.go2.base import require_go2_record


class MixedSequenceWorlds:
    def __init__(self,cases_file,focus_episodes,device,phase_span_s=1.):
        self.cases=json.loads(Path(cases_file).read_text(encoding='utf-8'))
        self.device=device
        self.phase_span_s=phase_span_s
        specs=[c['spec'] for c in self.cases]
        self.names={s['name']:i for i,s in enumerate(specs)}
        count=len(specs);slots=max(len(s['objects']) for s in specs)
        knots=1+max(len(o.get('motion',{}).get('times',[0.,1.])) for s in specs for o in s['objects'])
        actors=np.zeros((count,slots,11),dtype=np.float32)
        times=np.broadcast_to(1e6+np.arange(knots),(count,slots,knots)).copy().astype(np.float32)
        offsets=np.zeros((count,slots,knots,2),dtype=np.float32)
        duration=np.ones((count,slots),dtype=np.float32);repeat=np.zeros((count,slots),dtype=bool)
        barriers=[]
        for i,s in enumerate(specs):
            ordered=sorted(s['objects'],key=lambda o:'motion' in o)
            barriers.append(sum('motion' not in o for o in ordered))
            for j,o in enumerate(ordered):
                actors[i,j,:2]=o['center'];actors[i,j,7]=1.
                actors[i,j,8:10]=o['half_size'];actors[i,j,10]=o.get('yaw',0.)
                motion=o.get('motion',dict(times=[0.,1.],offsets=[[0.,0.],[0.,0.]]))
                k=len(motion['times']);times[i,j,:k]=motion['times']
                offsets[i,j,:k]=motion['offsets'];offsets[i,j,k:]=motion['offsets'][-1]
                duration[i,j]=motion['times'][-1];repeat[i,j]=motion.get('repeat',False)
        actors[:,:,4]=np.linalg.norm(actors[:,:,8:10],axis=-1)
        arrays=dict(actors=actors,motion_times=times,motion_offsets=offsets,
            motion_duration=duration,motion_repeat=repeat,barrier_count=np.array(barriers),
            pose=np.array([s['start'] for s in specs],dtype=np.float32),
            goal=np.array([s['goal'] for s in specs],dtype=np.float32),
            limits=np.array([s['limits'] for s in specs],dtype=np.float32))
        self.templates={k:torch.as_tensor(v,device=device) for k,v in arrays.items()}
        self.mixed=torch.tensor([i for i,s in enumerate(specs) if s['family']=='mixed'],device=device)
        self.static=torch.tensor([i for i,s in enumerate(specs) if s['family']=='static'],device=device)
        weight=np.ones(count,dtype=np.float32);starts=[]
        for row in json.loads(Path(focus_episodes).read_text(encoding='utf-8')) if focus_episodes else []:
            require_go2_record(row)
            if row['family']!='mixed' or not row['collision']:continue
            case=self.names[row['task']];weight[case]=3.
            contact=min(e['physics_time_s'] for e in row['contact_events'])
            with np.load(row['source']) as a:
                for lead in (3.5,2.5,1.5):
                    i=int(np.argmin(abs(a['time']+.02-(contact-lead))))
                    if i<1 or a['clearance'][i]<.15 or a['tilt'][i]>.15:continue
                    pose=a['pose'][i]
                    xy_velocity=(a['pose'][i,:2]-a['pose'][i-1,:2])/.02
                    lateral=-xy_velocity[0]*np.sin(pose[2])+xy_velocity[1]*np.cos(pose[2])
                    starts.append([case,a['time'][i]+.02,*pose,*a['true_twist'][i],lateral,*a['command'][i]])
        self.weights=torch.tensor(weight,device=device)[self.mixed]
        self.starts=torch.tensor(np.array(starts),device=device,dtype=torch.float32)

    def sample(self,batch,generator,calibration):
        world=sample_world(batch,self.device,generator,'motor',calibration)
        rows=torch.arange(batch,device=self.device)
        group=torch.bucketize((rows+.5)/batch,torch.tensor([.125,.25,.75],device=self.device))
        if not len(self.starts):group=group.clamp_max(2)
        indices=self.mixed[torch.multinomial(self.weights,batch,replacement=True,generator=generator)]
        ordinary=group<2
        indices[ordinary]=self.static[torch.randint(len(self.static),(int(ordinary.sum()),),device=self.device,generator=generator)]
        encounter=group==3
        if encounter.any():
            chosen=self.starts[torch.randint(len(self.starts),(int(encounter.sum()),),device=self.device,generator=generator)]
            indices[encounter]=chosen[:,0].long()
        world.update({k:v[indices].clone() for k,v in self.templates.items()})
        world['time_offset']=self.phase_span_s*torch.rand(batch,device=self.device,generator=generator)
        world['initial_velocity']=torch.zeros(batch,2,device=self.device)
        world['initial_lateral']=torch.zeros(batch,device=self.device)
        world['previous_command']=torch.zeros(batch,2,device=self.device)
        if encounter.any():
            world['time_offset'][encounter]=chosen[:,1]
            world['pose'][encounter]=chosen[:,2:5]
            world['initial_velocity'][encounter]=chosen[:,5:7]
            world['initial_lateral'][encounter]=chosen[:,7]
            world['previous_command'][encounter]=chosen[:,8:10]
        arrival=group==0
        world['pose'][arrival]=world['goal'][arrival]-world['pose'].new_tensor([.55,0.,0.])
        world['barrier_count'][arrival]=0
        world['track_age']=torch.full(world['actors'].shape[:2],.14,device=self.device)
        world['subtask']=group
        world['subtask_names']=('arrival','static_retention','mixed_full','mixed_encounter')
        world['mixed_case_index']=indices
        return world

    def description(self):
        return dict(cases=len(self.cases),mixed_cases=len(self.mixed),static_cases=len(self.static),
            safe_encounter_starts=len(self.starts),sampling=('12.5% arrival, 12.5% static retention, 50% full mixed, 25% pre-contact encounter starts'
                if len(self.starts) else '12.5% arrival, 12.5% static retention, 75% full mixed; no historical resets'),
            weights='Contact cases weight 3; other mixed cases weight 1',
            full_start_phase_span_s=self.phase_span_s,
            reuse='Only reset pose, twist, prior command and environmental phase; neural state reset; new on-policy actions and intentions, no old PPO transitions',
            starts=self.starts.cpu().tolist())
