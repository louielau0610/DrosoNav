"""Shared neural adapter and hDeltaK/PFG research reference.

The split recurrence, unequal synaptic time scales and disinhibitory writing
follow the computational motif of Lanz et al., Nature 2026. Sensory encoding,
motor decoding and the robot objective are trainable engineering extensions;
these are not measured MaleCNS weights. There is no route ranker, feasibility
mask, safety override or terminal tracker. The checkpoint factory also loads the
spatial/descending-pathway candidate; it does not add an external controller.
"""
from dataclasses import asdict, dataclass
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class BioParameters:
    units: int = 32
    hidden: int = 64
    step_s: float = .1
    object_slots: int = 4
    forward_limit_mps: float = .75
    reverse_limit_mps: float = .25
    turn_limit_rps: float = 1.1
    multiscale_goal: bool = True
    raw_tracks: bool = True
    activation: str = 'rectified'
    circuit_version: int = 3


def checkpoint_parameters(payload):
    # Version 1 is retained only to reproduce the existing research reference.
    parameters = dict(circuit_version=1)
    parameters.update(payload['parameters'])
    return BioParameters(**parameters)


EGO_FEATURES = ('goal_x', 'goal_y', 'sin_heading', 'cos_heading', 'forward_speed',
                'yaw_rate', 'previous_forward', 'previous_turn', 'heading_std',
                'left_boundary', 'right_boundary', 'back_boundary', 'front_boundary')
OBJECT_FEATURES = ('relative_x', 'relative_y', 'velocity_x', 'velocity_y',
                   'radius', 'age', 'position_std', 'present')
SHAPE_FEATURES = ('half_length', 'half_width', 'sin_double_orientation', 'cos_double_orientation')
CORNER_FEATURES = tuple(f'corner_{j}_{axis}' for j in range(4) for axis in ('x','y'))


def encode_observation(pose, twist, goal, limits, objects, previous, heading_std, multiscale_goal=False, body_frame=False, geometry_version=0):
    """Coordinate/scale conversion only. Objects are causal track estimates.

    Batched objects: [world x,y,vx,vy,radius,age,std,present], with version 3
    appending measured half-length, half-width and world-frame box orientation.
    Version 2 uses the robot frame for goal, object positions and velocities;
    version 1 used the goal-heading frame. Map boundaries are
    axis-aligned world distances. No action or risk is computed.
    """
    reference = pose[:, 2] if body_frame else goal[:, 2]
    c, s = reference.cos(), reference.sin()
    def rotate(v):
        return torch.stack((v[..., 0]*c[:, None]+v[..., 1]*s[:, None],
                            -v[..., 0]*s[:, None]+v[..., 1]*c[:, None]), -1)
    delta = rotate((goal[:, :2]-pose[:, :2])[:, None])[:, 0]
    scaled_goal = torch.asinh(delta/.1)/3. if multiscale_goal else delta/torch.tensor([8.,4.],device=delta.device)
    heading = pose[:, 2] if body_frame else pose[:, 2]-goal[:, 2]
    ego = torch.stack((scaled_goal[:, 0], scaled_goal[:, 1], heading.sin(), heading.cos(),
        twist[:, 0]/.75, twist[:, 1]/1.1, previous[:, 0]/.75, previous[:, 1]/1.1,
        heading_std, (limits[:, 3]-pose[:, 1])/3., (pose[:, 1]-limits[:, 2])/3.,
        (pose[:, 0]-limits[:, 0])/10., (limits[:, 1]-pose[:, 0])/10.), -1)
    relative = rotate(objects[..., :2]-pose[:, None, :2])/4.
    velocity = rotate(objects[..., 2:4])/1.2
    extent=objects[...,4:5]
    if geometry_version==4:
        # Encode the measured box surface, not the fictitious free-space area
        # filled by its circumcircle. This is a range feature, not an action,
        # body-clearance score, collision predictor or veto.
        delta_world=objects[...,:2]-pose[:,None,:2]
        ca,sa=objects[...,10].cos(),objects[...,10].sin()
        local=torch.stack((delta_world[...,0]*ca+delta_world[...,1]*sa,
                           -delta_world[...,0]*sa+delta_world[...,1]*ca),-1)
        surface_range=(local.abs()-objects[...,8:10]).clamp_min(0.).norm(dim=-1)
        extent=(delta_world.norm(dim=-1)-surface_range)[...,None]
    obj = torch.cat((relative, velocity, extent, objects[..., 5:6]/2.,
                     objects[..., 6:8]), -1)
    if geometry_version>=3:
        angle=objects[...,10]-reference[:,None]
        obj=torch.cat((obj,objects[...,8:10],(2*angle).sin()[...,None],(2*angle).cos()[...,None]),-1)
    if geometry_version>=5:
        # Coordinates of the measured surface, without selecting a passage or
        # computing an action. A shared neural encoder treats corners as a set.
        offsets=objects[...,8:10].unsqueeze(-2)*objects.new_tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
        ca,sa=angle.cos()[...,None],angle.sin()[...,None]
        corners=relative[:,:,None]+torch.stack((offsets[...,0]*ca-offsets[...,1]*sa,
                                               offsets[...,0]*sa+offsets[...,1]*ca),-1)/4.
        obj=torch.cat((obj,corners.flatten(-2)),-1)
    obj = obj*objects[..., 7:8]
    bounded = obj.clamp(-4., 4.)
    if geometry_version>=3:
        # These fields are physical extents in metres. Clipping a long wall's
        # half-length moves its apparent endpoints and fabricates free space.
        bounded = torch.cat((bounded[..., :4], obj[..., 4:5], bounded[..., 5:8],
                             obj[..., 8:10], bounded[..., 10:]), -1)
    return ego.clamp(-4., 4.), bounded


class SplitNavigationNetwork(nn.Module):
    """Two coupled populations own the complete continuous motor command.

    H stores slowly revisable context through P->H slow recurrent excitation.
    P receives current evidence and H->P fast feedback. A learned inhibitory
    input opens/closes the H writing loop. A shared inhibitory pool mediates
    competition. Both populations, and only these populations, feed motor cells.
    State is (rates, synaptic-rise, synaptic-output, motor-cell output).
    """
    def __init__(self, parameters=None):
        super().__init__()
        self.p = parameters or BioParameters()
        n, hidden = self.p.units, self.p.hidden
        object_size=len(OBJECT_FEATURES)+(len(SHAPE_FEATURES) if self.p.circuit_version>=3 else 0)
        self.object_encoder = nn.Sequential(nn.Linear(object_size, 32), nn.Tanh(), nn.Linear(32, 24), nn.Tanh())
        if self.p.circuit_version>=5:
            self.surface_encoder=nn.Sequential(nn.Linear(2,16),nn.Tanh(),nn.Linear(16,24),nn.Tanh())
            # A zero residual makes inherited object features initially intact.
            nn.init.zeros_(self.surface_encoder[2].weight);nn.init.zeros_(self.surface_encoder[2].bias)
            self.attention_raw_gain=nn.Parameter(torch.full((2,),-math.log(2.)))
        if self.p.circuit_version >= 2:
            # Two learned queries can follow different objects as the populations
            # evolve. A null token represents no obstacle; padding never competes.
            self.object_query = nn.Linear(len(EGO_FEATURES)+2*n, 48)
        context_size = 48 if self.p.circuit_version >= 2 else 24
        self.encoder = nn.Sequential(nn.Linear(len(EGO_FEATURES)+context_size, hidden), nn.Tanh(), nn.Linear(hidden, 2*n))
        self.release = nn.Linear(2*n, n, bias=False)
        self.decoder = nn.Sequential(nn.Linear(2*n, hidden), nn.Tanh(), nn.Linear(hidden, 2))
        self.raw = nn.Parameter(torch.tensor([0., 0., 0., 0., 0., 0.]))
        angles = torch.arange(n)*2*math.pi/n
        distance = torch.atan2((angles[:, None]-angles).sin(), (angles[:, None]-angles).cos())
        kernel = torch.exp(-distance.square()/(2*.35**2))
        self.register_buffer('kernel', kernel/kernel.sum(-1, keepdim=True))
        nn.init.normal_(self.release.weight, std=.015)
        nn.init.normal_(self.decoder[-1].weight, std=.03)
        nn.init.zeros_(self.decoder[-1].bias)
        if self.p.activation=='rectified':
            with torch.no_grad():
                self.raw[0]=1.;self.raw[1]=-.5
                self.encoder[-1].bias[n:]=-2.

    def initial(self, batch, device=None):
        device = device or self.raw.device
        z = torch.zeros(batch, 2*self.p.units+1, device=device)
        return z, z.clone(), z.clone(), torch.zeros(batch, 2, device=device)

    def step(self, ego, objects, state, dt=None, intervention=None):
        dt = self.p.step_s if dt is None else dt
        n = self.p.units
        r, rise, syn, motor = state
        features = self.object_encoder(objects[..., :self.object_encoder[0].in_features])
        if self.p.circuit_version>=5:
            corners=objects[...,12:].reshape(*objects.shape[:2],4,2)
            features=features+self.surface_encoder(corners).mean(-2)
        attention = None
        if self.p.circuit_version >= 2:
            tokens = torch.cat((features, torch.zeros_like(features[:, :1])), 1)
            present = torch.cat((objects[..., 7]>0, torch.ones_like(objects[:, :1, 7], dtype=torch.bool)), 1)
            query = self.object_query(torch.cat((ego, r[:, :2*n]), -1)).reshape(-1, 2, 24)
            if self.p.circuit_version>=5:
                # Smooth query normalization prevents unbounded logit scale.
                # H/P still change query direction; each head learns its gain.
                query=query/torch.sqrt(1.+query.square().mean(-1,keepdim=True))
                attention_gain=.5+1.5*self.attention_raw_gain.sigmoid()
                query=query*attention_gain[None,:,None]
            scores = (query@tokens.transpose(1, 2))/math.sqrt(24.)
            attention = scores.masked_fill(~present[:, None], -1e4).softmax(-1)
            context = (attention@tokens).flatten(1)
        else:
            context = (features*objects[..., 7:8]).sum(1)
        encoded = self.encoder(torch.cat((ego, context), -1))
        drive, gate_input = encoded.split(n, -1)
        h, p, inhibition = r[:, :n], r[:, n:2*n], r[:, -1:]
        sh, sp, si = syn[:, :n], syn[:, n:2*n], syn[:, -1:]
        recurrence, lateral, input_gain, gate_gain, slow, motor_tau = (
            1.+2.*self.raw[0].sigmoid(), .3+1.7*self.raw[1].sigmoid(),
            1.+3.*self.raw[2].sigmoid(), .5+3.5*self.raw[3].sigmoid(),
            .3+1.2*self.raw[4].sigmoid(), .04+.16*self.raw[5].sigmoid())
        gate = torch.sigmoid(gate_input+self.release(torch.cat((h, p), -1)))
        if intervention == 'no_gate': gate = torch.zeros_like(gate)
        if intervention == 'no_recurrence': recurrence = recurrence*0.
        h_input=recurrence*(sp@self.kernel.T)-lateral*si-gate_gain*gate
        feedback = sh@self.kernel.T
        if self.p.circuit_version >= 2:
            # Releasing H also removes its outdated drive to P, allowing current
            # sensory evidence to rewrite the action before slow traces decay.
            feedback = feedback*(1.-gate)
        p_input=input_gain*drive+recurrence*feedback-lateral*si
        if self.p.activation=='rectified':
            if self.p.circuit_version >= 2:
                target_h=F.softplus(h_input,beta=4.)-F.softplus(h_input-1.,beta=4.)
                # The former hard upper clamp killed sensory gradients in most P
                # cells. This bounded rate retains a gradient above the old cap.
                positive = F.softplus(p_input, beta=4.)
                target_p = positive/(1.+positive)
            else:
                target_h=h_input.clamp(0.,1.)
                target_p=p_input.clamp(0.,1.)
            target_i=2.*(h.mean(-1,keepdim=True)+p.mean(-1,keepdim=True))
        else:
            target_h=h_input.sigmoid();target_p=p_input.sigmoid()
            target_i=(h.mean(-1,keepdim=True)+p.mean(-1,keepdim=True))*.5
        target = torch.cat((target_h, target_p, target_i), -1)
        # Positive exponential updates; every right-hand side uses old state.
        r = r+(1.-math.exp(-dt/.12))*(target-r)
        rise = rise+(1.-math.exp(-dt/.04))*(state[0]-rise)
        tau = torch.cat((torch.full((n,), .12, device=r.device), slow.expand(n),
                         torch.full((1,), .12, device=r.device)))
        syn = syn+(1.-torch.exp(-dt/tau))*(state[1]-syn)
        if self.p.circuit_version >= 2:
            # Learned release accelerates removal of stale P->H excitation.
            p_tau = slow*(1.-gate)+.12*gate
            p_syn = state[2][:, n:2*n]+(1.-torch.exp(-dt/p_tau))*(state[1][:, n:2*n]-state[2][:, n:2*n])
            syn = torch.cat((syn[:, :n], p_syn, syn[:, -1:]), -1)
        activity = r[:, :2*n]
        raw = self.decoder(activity)
        # These are output ranges of motor neurons, not a separate action veto.
        span = self.p.forward_limit_mps+self.p.reverse_limit_mps
        center = (self.p.forward_limit_mps-self.p.reverse_limit_mps)/2.
        request = torch.stack((center+span/2.*raw[:, 0].tanh(),
                               self.p.turn_limit_rps*raw[:, 1].tanh()), -1)
        motor = motor+(1.-torch.exp(-dt/motor_tau))*(request-motor)
        diagnostics = dict(H=r[:, :n], P=r[:, n:2*n], inhibition=r[:, -1],
                           release=gate, raw_command=request, motor_logits=raw)
        if attention is not None: diagnostics['object_attention'] = attention
        if self.p.circuit_version>=5:
            diagnostics.update(attention_query_norm=query.norm(dim=-1),
                               attention_gain=attention_gain[None].expand(ego.shape[0],-1))
        return motor, (r, rise, syn, motor), diagnostics

    def budget(self):
        features=list(OBJECT_FEATURES)
        if self.p.circuit_version==4:features[4]='surface_extent'
        if self.p.circuit_version>=3:features+=SHAPE_FEATURES
        if self.p.circuit_version>=5:features+=CORNER_FEATURES
        return dict(parameters=asdict(self.p), trainable_parameters=sum(v.numel() for v in self.parameters()),
            dynamic_scalars=3*(2*self.p.units+1)+2, fixed_kernel_scalars=self.kernel.numel(),
            object_features=features,
            coordinate_frame='robot' if self.p.circuit_version>=2 else 'goal heading',
            authority='direct forward/yaw command; no public planner, candidate mask, PFL, PI or terminal controller',
            biology='hDeltaK/PFG-inspired split recurrence; robot encoders/readout learned, not MaleCNS reconstruction')


def model_from_checkpoint(payload):
    parameters=checkpoint_parameters(payload)
    architecture=payload.get('architecture','split')
    if architecture in ('directional_gru_v1','directional_gru_v2'):
        from channel_competition.gru_navigation import DirectionalGRUNetwork,BodyAwareGRUNetwork
        model=(BodyAwareGRUNetwork if architecture=='directional_gru_v2' else DirectionalGRUNetwork)(parameters)
    elif architecture=='spatial_turn_v1':
        from channel_competition.spatial_navigation import SpatialTurnNetwork
        model=SpatialTurnNetwork(parameters)
    elif architecture=='fly_circuit_v2':
        from channel_competition.fly_navigation import FlyNavigationNetwork
        model=FlyNavigationNetwork(parameters)
    elif architecture in ('fly_circuit_v3','fly_circuit_v4','fly_circuit_v5','fly_circuit_v6','fly_circuit_v7','fly_circuit_v8','fly_circuit_v9','fly_circuit_v10','fly_circuit_v11','fly_circuit_v12','fly_circuit_v13','fly_circuit_v14','fly_circuit_v15','fly_circuit_v16','fly_circuit_v17','fly_circuit_v18','fly_circuit_v19','fly_circuit_v20','fly_circuit_v21','fly_circuit_v22','fly_circuit_v23','fly_circuit_v24','fly_circuit_v25'):
        from channel_competition.fly_navigation import FlyIntentNetwork,FlyIntentCompetitionNetwork,FlyLocalGoalNetwork,FlyPredictiveNavigationNetwork,FlyForecastNavigationNetwork,FlyIntendedMotionNetwork,FlyMotionDirectionNetwork,FlyBodyFieldNetwork,FlyNormalizedMotionNetwork,FlyBoundaryFieldNetwork,FlyFrontalMotionNetwork,FlyTurningBodyNetwork,FlyAdaptiveBodyNetwork,FlyTemporalRiskNetwork,FlyGoalMemoryNetwork,FlyTopographicMotionNetwork,FlyContextValueNetwork,FlyPopulationReadoutNetwork,FlyBoundedPopulationNetwork,FlyIntentFeedbackNetwork,FlyPassageFeedbackNetwork
        from channel_competition.fly_navigation import FlyMotionConsolidationNetwork,FlyProgressRevisionNetwork
        model={'fly_circuit_v3':FlyIntentNetwork,'fly_circuit_v4':FlyIntentCompetitionNetwork,
               'fly_circuit_v5':FlyLocalGoalNetwork,'fly_circuit_v6':FlyPredictiveNavigationNetwork,
               'fly_circuit_v7':FlyForecastNavigationNetwork,'fly_circuit_v8':FlyIntendedMotionNetwork,
               'fly_circuit_v9':FlyMotionDirectionNetwork,'fly_circuit_v10':FlyBodyFieldNetwork,
               'fly_circuit_v11':FlyNormalizedMotionNetwork,'fly_circuit_v12':FlyGoalMemoryNetwork,
               'fly_circuit_v13':FlyTopographicMotionNetwork,'fly_circuit_v14':FlyBoundaryFieldNetwork,
               'fly_circuit_v15':FlyFrontalMotionNetwork,'fly_circuit_v16':FlyTurningBodyNetwork,'fly_circuit_v17':FlyAdaptiveBodyNetwork,'fly_circuit_v18':FlyTemporalRiskNetwork,'fly_circuit_v19':FlyContextValueNetwork,'fly_circuit_v20':FlyPopulationReadoutNetwork,'fly_circuit_v21':FlyBoundedPopulationNetwork,'fly_circuit_v22':FlyIntentFeedbackNetwork,'fly_circuit_v23':FlyPassageFeedbackNetwork,'fly_circuit_v24':FlyMotionConsolidationNetwork,'fly_circuit_v25':FlyProgressRevisionNetwork}[architecture](parameters)
    elif architecture in ('fly_circuit_v26','fly_circuit_v27','fly_circuit_v28'):
        from channel_competition.restart_network import FlyApproachResponseNetwork,FlyMotionOnsetNetwork,FlySelectiveOnsetNetwork
        model={cls.architecture:cls for cls in (FlyApproachResponseNetwork,FlyMotionOnsetNetwork,FlySelectiveOnsetNetwork)}[architecture](parameters)
    elif architecture in ('fly_circuit_v29','fly_circuit_v29_turn','fly_circuit_v30','fly_circuit_v30_near',
                          'fly_circuit_v30_command','fly_circuit_v30_persistent','fly_circuit_v31',
                          'fly_circuit_v31_opponent','fly_circuit_v32','fly_circuit_v32_confident'):
        from channel_competition.object_motion import (
            FlyCommandPaceNetwork, FlyCrossingPaceNetwork, FlyNearCrossingPaceNetwork, FlyObjectMotionNetwork,
            FlyObjectTurnNetwork, FlyPersistentPaceNetwork, FlyPassageResponseNetwork, FlyOpponentPassageNetwork,
            FlyDirectionalContactNetwork, FlyConfidentContactNetwork)
        model={m.architecture:m for m in (FlyObjectMotionNetwork,FlyObjectTurnNetwork,
               FlyCrossingPaceNetwork,FlyNearCrossingPaceNetwork,FlyCommandPaceNetwork,
               FlyPersistentPaceNetwork,FlyPassageResponseNetwork,FlyOpponentPassageNetwork,
               FlyDirectionalContactNetwork,FlyConfidentContactNetwork)}[architecture](parameters)
    elif architecture == 'fly_circuit_v33':
        from channel_competition.crossing_choice import FlyCrossingChoiceNetwork
        model = FlyCrossingChoiceNetwork(parameters)
    elif architecture in ('fly_circuit_v34', 'fly_circuit_v34_surface'):
        from channel_competition.passage_intent import FlyPassageIntentNetwork, FlySurfacePassageIntentNetwork
        cls = FlySurfacePassageIntentNetwork if architecture.endswith('_surface') else FlyPassageIntentNetwork
        model = cls(parameters)
    elif architecture == 'fly_circuit_v35':
        from channel_competition.wall_retention import FlyWallRetentionNetwork
        model = FlyWallRetentionNetwork(parameters)
    elif architecture in ('fly_circuit_v36','fly_circuit_v36_stable','fly_circuit_v36_progress'):
        from channel_competition.wall_entry import FlyProgressWallEntryNetwork, FlyStableWallEntryNetwork, FlyWallEntryNetwork
        model = {cls.architecture:cls for cls in (FlyWallEntryNetwork,FlyStableWallEntryNetwork,
                                                 FlyProgressWallEntryNetwork)}[architecture](parameters)
    elif architecture == 'fly_circuit_v37':
        from channel_competition.passage_recovery import FlyPassageRecoveryNetwork
        model = FlyPassageRecoveryNetwork(parameters)
    elif architecture=='split':
        model=SplitNavigationNetwork(parameters)
    else:
        raise ValueError(f'Unknown neural architecture: {architecture}')
    model.load_state_dict(payload['model'])
    return model


def neural_motor_command(model,latent,neural):
    """Decode at the architecture's declared exploration location."""
    return model.motor_command(latent,neural) if hasattr(model,'motor_command') else model.decode(latent)


class BioNavigator:
    """Simulation adapter. All conditional labels below are reporting only."""
    direct_motor = True

    def __init__(self, course, checkpoint, intervention=None, sampling_mode='deployment', sampling_seed=0,intent_seed=None):
        torch.set_num_threads(1)
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.model = model_from_checkpoint(payload).eval()
        self.training = payload.get('training', {})
        self.course, self.checkpoint, self.intervention = course, str(checkpoint), intervention
        self.state = self.model.initial(1)
        self.sampling_mode=sampling_mode
        self.intent_generator=torch.Generator().manual_seed(sampling_seed+100003 if intent_seed is None else intent_seed)
        self.motor_generator=torch.Generator().manual_seed(sampling_seed+200003)
        if sampling_mode!='deployment' and not (sampling_mode=='motor_only' and self.model.architecture.startswith('directional_gru')) and not hasattr(self.model,'intention_distribution'):
            raise ValueError('Intention sampling diagnostics require a fly intention checkpoint')
        self.previous = np.zeros(2)
        self.last_step = None
        self.trace = []
        self.update_steps = round(self.model.p.step_s/.02)
        self.mode, self.switches, self.updates = 0, 0, 0

    def observation(self, pose, twist, variance, tracks, step):
        objects = np.zeros((self.model.p.object_slots, 11 if self.model.p.circuit_version>=3 else 8), dtype=np.float32)
        observed = []
        for identity, track in tracks.tracks.items():
            age = max(0., (step-track['step'])*.02)
            x,cov = (track['x'],track['p']) if self.model.p.raw_tracks else tracks.predict(track,age)
            observed.append((np.linalg.norm(x[:2]-pose[:2]), identity, x, age, cov, track['radius']))
        selected = sorted(observed, key=lambda q:q[0])[:len(objects)]
        self.slot_identities = [item[1] for item in selected]
        for j, (_, identity, x, age, cov, radius) in enumerate(selected):
            objects[j,:8] = [*x[:4], radius, age, np.sqrt(max(0., np.linalg.eigvalsh(cov[:2,:2])[-1])), 1.]
            if self.model.p.circuit_version>=3:
                track=tracks.tracks[identity];objects[j,8:]=[*track['half_size'],track['yaw']]
        def tensor(x):return torch.as_tensor(np.asarray(x), dtype=torch.float32)[None]
        ego, encoded = encode_observation(tensor(pose), tensor(twist), tensor(self.course.goal),
            tensor(self.course.limits), tensor(objects), tensor(self.previous), tensor(np.sqrt(variance)).reshape(1),
            self.model.p.multiscale_goal, self.model.p.circuit_version>=2, self.model.p.circuit_version)
        if getattr(self.model, 'requires_associated_tracks', False):
            keys = encoded.new_zeros((1, len(objects), 1))
            keys[0, :len(selected), 0] = encoded.new_tensor(self.slot_identities)
            encoded = torch.cat((encoded, keys), dim=-1)
        return ego, encoded

    @torch.no_grad()
    def command(self, pose, twist, variance, tracks, step):
        if self.last_step is None or step-self.last_step >= self.update_steps:
            ego, objects = self.observation(pose, twist, variance, tracks, step)
            dt = self.model.p.step_s if self.last_step is None else (step-self.last_step)*.02
            if self.sampling_mode=='deployment':
                options=dict(generator=self.intent_generator) if getattr(self.model,'deployment_intent_renewal',False) else {}
                command, self.state, neural = self.model.step(ego, objects, self.state, dt, self.intervention,**options)
            else:
                sample_intent=self.sampling_mode in ('intent_only','joint')
                options={} if self.model.architecture.startswith('directional_gru') else dict(
                    sample_intent=sample_intent,renewal=sample_intent,generator=self.intent_generator)
                mean,_,self.state,neural=self.model.policy(ego,objects,self.state,dt,with_value=False,**options)
                residual=self.model.log_std.exp()*torch.randn(mean.shape,generator=self.motor_generator)
                if self.sampling_mode in ('intent_only','conditional_mean'):residual.zero_()
                command=neural_motor_command(self.model,mean+residual,neural)
                neural['motor_residual']=residual
                if self.model.architecture.startswith('directional_gru'):neural['motor_logits']=mean+residual
                motor_logp=(self.model.motor_log_prob(mean,neural,neural['motor_logits'])
                    if hasattr(self.model,'motor_log_prob') else
                    torch.distributions.Normal(mean,self.model.log_std.exp()).log_prob(neural['motor_logits']).sum(-1))
                neural['behavior_log_prob']=motor_logp+neural.get('intent_log_prob',0.)
            self.previous = command[0].numpy().copy()
            self.last_step = step
            self.updates += 1
            self.trace.append(dict(time_s=step*.02, observation=ego[0].tolist(), objects=objects[0].tolist(),
                object_identities=list(self.slot_identities),
                command=self.previous.tolist(), **{k:v[0].tolist() for k,v in neural.items()}))
        # Diagnostics never feed back into the command or neural state.
        old_mode = self.mode
        v, w = self.previous
        self.mode = (4 if np.linalg.norm(pose[:2]-self.course.goal[:2])<.35 else
                     5 if v<-.04 else 0 if abs(v)<.04 else 2 if w>.1 else 3 if w<-.1 else 1)
        self.switches += int(self.mode != old_mode)
        return self.previous.copy()

    def budget(self):
        return dict(**self.model.budget(), checkpoint=self.checkpoint, training=self.training, intervention=self.intervention,
                    neural_updates=self.updates, public_planner_calls=0,sampling_mode=self.sampling_mode)
