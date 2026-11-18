"""Candidate A: directional sensory columns and bilateral fast/sustained activity.

PFL goal comparison and descending-neuron time-scale diversity motivate the
functional organization. These are learned robot computations, not measured fly
connections. Ray casting encodes causal tracked surfaces, not routes or actions.
"""
from dataclasses import asdict
import math
import torch
from torch import nn
from torch.nn import functional as F
from channel_competition.bio_navigation import BioParameters


def directional_field(ego, objects, directions, maximum_range=5., include_motion=False, measured_half_size=None,
                      use_margin_uncertainty=False):
    """Nearest tracked rectangle / known boundary along each body-frame bearing.

    Range, radial relative velocity, age, uncertainty, hit and object-source flag.
    Full tracked box extents remain the existing simulated perception assumption;
    this is not a LiDAR driver, optical flow model, TTC or collision predictor.
    include_motion appends geometric retinal angular velocity (rad/s) and
    projected object angular width (rad); the original six fields are unchanged.
    """
    angle=.5*torch.atan2(objects[...,10],objects[...,11]+(objects[...,7]==0))
    c,s=angle.cos(),angle.sin()
    center=objects[...,:2]*4.
    origin=torch.stack((-center[...,0]*c-center[...,1]*s,
                         center[...,0]*s-center[...,1]*c),-1)
    dx,dy=directions[:,0],directions[:,1]
    rays=torch.stack((c[...,None]*dx+s[...,None]*dy,
                     -s[...,None]*dx+c[...,None]*dy),-1)
    parallel=rays.abs()<1e-6
    denominator=torch.where(parallel,torch.ones_like(rays),rays)
    half=objects[...,8:10]
    a=(-half[:,:,None]-origin[:,:,None])/denominator
    b=(half[:,:,None]-origin[:,:,None])/denominator
    entry,leave=torch.minimum(a,b),torch.maximum(a,b)
    inside=origin.abs()<=half
    entry=torch.where(parallel,torch.where(inside[:,:,None],-torch.inf,torch.inf),entry)
    leave=torch.where(parallel,torch.where(inside[:,:,None],torch.inf,-torch.inf),leave)
    entry,leave=entry.amax(-1).clamp_min(0.),leave.amin(-1)
    valid=(leave>=entry)&(objects[...,7,None]>0)
    distance=torch.where(valid,entry,torch.full_like(entry,maximum_range))
    if measured_half_size is not None:
        # Inside the body's expanded box, entry distance is zero for every ray.
        # Retain zero on inward bearings; outward bearings can still see another
        # surface. The closest point of the measured box determines the normal.
        toward = origin.clamp(-measured_half_size, measured_half_size) - origin
        in_margin = inside.all(-1) & (toward != 0.).any(-1)
        outward = (rays * toward[..., None, :]).sum(-1) <= 0.
        release = in_margin[..., None] & outward
        outward_range = maximum_range
        if use_margin_uncertainty:
            depth = (half - origin.abs()).amin(-1)
            sigma = objects[..., 6].clamp_min(1e-6)
            fraction = ((depth - sigma) / (2.*sigma)).clamp(0., 1.)
            outward_range = maximum_range * (fraction.square() * (3. - 2.*fraction))[..., None]
        distance = torch.where(release, outward_range, distance)
    nearest,index=distance.min(1)
    radial=(objects[...,2,None]*1.2-ego[:,4,None,None]*.75)*dx+objects[...,3,None]*1.2*dy
    attributes=torch.stack((radial/1.2,objects[...,5,None].expand_as(radial)*2./1.2,
                            objects[...,6,None].expand_as(radial)), -1)
    selected=attributes.gather(1,index[:,None,:,None].expand(-1,1,-1,3)).squeeze(1)
    # Map limits are already available to every current navigator.
    wx=ego[:,3,None]*dx-ego[:,2,None]*dy
    wy=ego[:,2,None]*dx+ego[:,3,None]*dy
    bx=torch.where(wx>=0,ego[:,12,None]*10.,ego[:,11,None]*10.)/wx.abs().clamp_min(1e-6)
    by=torch.where(wy>=0,ego[:,9,None]*3.,ego[:,10,None]*3.)/wy.abs().clamp_min(1e-6)
    boundary=torch.minimum(bx,by).clamp_min(0.)
    object_first=(nearest<boundary)&(nearest<maximum_range)
    ranges=torch.minimum(nearest,boundary).clamp(0.,maximum_range)
    selected=selected*object_first[...,None]
    # Stationary boundaries also have retinal/radial motion during ego travel.
    boundary_radial=-ego[:,4,None]*.75*dx/1.2
    selected=torch.cat((torch.where(object_first,selected[...,0],boundary_radial)[...,None],selected[...,1:]),-1)
    hit=ranges<maximum_range
    field=torch.cat((ranges[...,None]/maximum_range,selected*hit[...,None],
                     hit[...,None],object_first[...,None]),-1)
    if include_motion:
        # Analytic motion of tracked surfaces, not optical flow measured by a camera.
        tangent=-(objects[...,2,None]*1.2-ego[:,4,None,None]*.75)*dy+objects[...,3,None]*1.2*dx
        tangent=tangent.gather(1,index[:,None]).squeeze(1)
        tangent=torch.where(object_first,tangent,ego[:,4,None]*.75*dy)
        retinal_flow=tangent/ranges.clamp_min(.05)-ego[:,5,None]*1.1
        support=half[...,0,None]*(-c[...,None]*dy+s[...,None]*dx).abs()+half[...,1,None]*(s[...,None]*dy+c[...,None]*dx).abs()
        width=2.*torch.atan2(support,center.norm(dim=-1)[...,None].clamp_min(.05))
        width=width.gather(1,index[:,None]).squeeze(1)*object_first
        field=torch.cat((field,(retinal_flow*hit)[...,None],width[...,None]),-1)
    return field.transpose(1,2)


class SpatialTurnNetwork(nn.Module):
    architecture='spatial_turn_v1'

    def __init__(self, parameters=None):
        super().__init__()
        self.p=parameters or BioParameters(object_slots=8,circuit_version=3)
        angle=(torch.arange(64)+.5)*(2*math.pi/64)-math.pi
        self.register_buffer('directions',torch.stack((angle.cos(),angle.sin()),-1))
        self.spatial=nn.Sequential(nn.Conv1d(8,8,5,padding=2,padding_mode='circular'),nn.Tanh(),
                                  nn.Conv1d(8,8,5,padding=2,padding_mode='circular'),nn.Tanh())
        self.sensory=nn.Sequential(nn.Linear(64+7,self.p.hidden),nn.Tanh())
        n=self.p.units
        self.drive=nn.Linear(self.p.hidden,2*n)
        self.recurrence=nn.Linear(4*n,2*n,bias=False)
        self.update_gate=nn.Linear(self.p.hidden+2*n,n)
        self.raw_tau=nn.Parameter(torch.zeros(2))
        self.motor=nn.Sequential(nn.Linear(2*n,32),nn.Tanh(),nn.Linear(32,2))
        self.critic=nn.Sequential(nn.Linear(2*n,64),nn.Tanh(),nn.Linear(64,1))
        self.log_std=nn.Parameter(torch.tensor([-.8,-.4]))
        nn.init.normal_(self.motor[-1].weight,std=.03)
        nn.init.zeros_(self.motor[-1].bias)
        with torch.no_grad():self.motor[-1].bias[0]=.25
        nn.init.zeros_(self.critic[-1].weight);nn.init.zeros_(self.critic[-1].bias)

    def initial(self,batch,device=None):
        return tuple(torch.zeros(batch,2,self.p.units,device=device) for _ in range(2))

    def features(self,ego,objects):
        field=directional_field(ego,objects,self.directions)
        goal=.1*torch.sinh(3.*ego[:,:2])
        distance=goal.norm(dim=-1,keepdim=True)
        direction=goal/(distance+1e-6)
        alignment=direction@self.directions.T
        goal_range=(distance/(1.+distance)).expand_as(alignment)
        columns=torch.cat((field,alignment[:,None],goal_range[:,None]),1)
        # Weight sharing gives reflection-equivariant control, with no selected
        # avoidance side. Mirrored evidence can still reverse a learned action.
        bilateral=torch.stack((columns,columns.flip(-1)),1)
        encoded=self.spatial(bilateral.flatten(0,1))
        encoded=F.avg_pool1d(encoded,8).flatten(1).reshape(len(ego),2,-1)
        body=ego[:,[0,1,4,5,6,7,8]]
        reflected=body*body.new_tensor([1.,-1.,1.,-1.,1.,-1.,1.])
        features=self.sensory(torch.cat((encoded,torch.stack((body,reflected),1)),-1))
        return features,field

    def dynamics(self,features,state,dt=None,with_value=True):
        fast,sustained=state
        own=torch.cat((fast,sustained),-1)
        recurrent=torch.cat((own,own.flip(1)),-1)
        fast_target,slow_target=(self.drive(features)+self.recurrence(recurrent)).tanh().chunk(2,-1)
        gate=torch.sigmoid(self.update_gate(torch.cat((features,own),-1)))
        fast_tau=.08+.16*self.raw_tau[0].sigmoid()
        slow_tau=.3+.9*self.raw_tau[1].sigmoid()
        dt=self.p.step_s if dt is None else dt
        fast=fast+(1.-torch.exp(-dt/fast_tau))*(fast_target-fast)
        # Gate changes input integration, not an external motor smoothing filter.
        effective_tau=slow_tau*(1.-gate)+fast_tau*gate
        sustained=sustained+(1.-torch.exp(-dt/effective_tau))*(slow_target-sustained)
        activity=torch.cat((fast,sustained),-1)
        bilateral=self.motor(activity)
        mean=torch.stack((bilateral[:,:,0].mean(1),bilateral[:,0,1]-bilateral[:,1,1]),-1)
        # Value fitting must not move the actor outside its policy-loss clip.
        value=self.critic(activity.mean(1).detach()).squeeze(-1) if with_value else None
        return mean,value,(fast,sustained),gate

    def decode(self,latent):
        motor=latent.tanh()
        speed=torch.where(motor[:,0]>=0,motor[:,0]*self.p.forward_limit_mps,
                          motor[:,0]*self.p.reverse_limit_mps)
        return torch.stack((speed,motor[:,1]*self.p.turn_limit_rps),-1)

    def policy(self,ego,objects,state,dt=None,with_value=True):
        features,field=self.features(ego,objects)
        mean,value,state,gate=self.dynamics(features,state,dt,with_value)
        return mean,value,state,dict(directional_field=field,fast=state[0],sustained=state[1],
                                     update_gate=gate,motor_logits=mean)

    def step(self,ego,objects,state,dt=None,intervention=None):
        if intervention is not None:
            raise ValueError('H/P interventions do not apply to the spatial candidate')
        mean,_,state,neural=self.policy(ego,objects,state,dt,with_value=False)
        return self.decode(mean),state,neural

    def budget(self):
        return dict(architecture=self.architecture,parameters=asdict(self.p),
            trainable_parameters=sum(v.numel() for v in self.parameters()),
            deployment_parameters=sum(v.numel() for name,v in self.named_parameters()
                                      if not name.startswith('critic.') and name!='log_std'),
            dynamic_scalars=4*self.p.units,directional_columns=64,
            authority='Direct learned forward/reverse/yaw; no action veto, route teacher or terminal takeover',
            biology='PFL direction comparison and fast/sustained descending pathways inspire functions; not a connectome reconstruction',
            perception='Causal tracked rectangles and known map boundaries; not real LiDAR or visual looming')
