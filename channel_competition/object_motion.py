"""Motion history and near-body activity owned by associated sensory tracks."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from channel_competition.fly_navigation import FlyBoundedPopulationNetwork, body_directional_field


def smooth_fraction(value, lower, upper):
    fraction = ((value - lower) / (upper - lower)).clamp(0., 1.)
    return fraction.square() * (3. - 2. * fraction)


def same_tracks(keys, old_keys):
    return (keys[:, :, None] == old_keys[:, None, :]) & (keys > 0)[:, :, None]


def retained_crossing_need(keys, old_keys, previous, current, recruitment):
    matched = (same_tracks(keys,old_keys).to(current.dtype)*previous[:,None,:]).sum(-1)
    return torch.where(recruitment>0.,torch.maximum(matched,current),torch.zeros_like(current))


def object_history(keys, moving, sources, previous, dt, approach_floor, contrast_range):
    """Carry history by detection key. An unseen track starts with unknown motion."""
    old_keys, old_approach, old_background = previous
    valid = keys > 0
    matches = same_tracks(keys,old_keys)
    weights = matches.to(sources.dtype)
    approach = (weights * old_approach[:, None, :]).sum(-1)
    background = (weights * old_background[:, None, :]).sum(-1) + (~matches.any(-1)).to(sources.dtype)
    contrast = moving - background
    near = (1. - torch.exp(-sources)).sum(-1)
    decay = math.exp(-dt / .30)
    approach = decay * approach + (1. - decay) * near
    decay = math.exp(-dt / 3.)
    background = decay * background + (1. - decay) * moving
    near_activity = smooth_fraction(approach, approach_floor, 2. * approach_floor)
    onset = smooth_fraction(contrast, *contrast_range)
    response = near_activity * onset * valid
    return (keys, approach, background), contrast, response


class FlyObjectMotionNetwork(FlyBoundedPopulationNetwork):
    """Modulate each detection track's motion brake before the original saturating pool."""
    architecture = "fly_circuit_v29"
    requires_associated_tracks = True
    recurrent_state_names = ("fast", "adaptation", "sustained", "intent", "track_keys",
                             "object_approach", "object_background")

    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.anticipation.record_brake_sources = True
        self.motion_brake_change = nn.Parameter(torch.zeros(()))
        self.register_buffer("approach_floor", torch.tensor(.1))
        self.register_buffer("contrast_range", torch.tensor([0., 1.]))

    def initial(self, batch, device=None):
        parent = super().initial(batch, device)
        zeros = parent[0].new_zeros((batch, self.p.object_slots))
        return (*parent, zeros, torch.zeros_like(zeros), torch.ones_like(zeros))

    def features(self, ego, objects):
        if objects.shape[-1] != 13:
            raise ValueError("v29 requires the 12 measured box features and an associated track key")
        features, neural = super().features(ego, objects[:, :, :12].contiguous())
        fields = torch.cat((objects[:, :, 12:], neural["motion_reliability"][:, :, None],
                            neural["object_brake_sources"]), dim=-1).flatten(1)
        return torch.cat((features, fields[:, None].expand(-1, 2, -1)), dim=-1), neural

    def dynamics(self, features, state, dt=None, with_value=True, **options):
        width = self.p.object_slots * 4
        parent = features[:, :, :-width].contiguous()
        mean, value, updated, neural = super().dynamics(parent, state[:4], dt, with_value, **options)
        fields = features[:, 0, -width:].reshape(len(parent), self.p.object_slots, 4)
        keys, moving, sources = fields[:, :, 0], fields[:, :, 1], fields[:, :, 2:]
        history, contrast, response = object_history(keys, moving, sources, state[4:],
            self.p.step_s if dt is None else dt, self.approach_floor, self.contrast_range)
        gain = self.motion_brake_change.clamp(-1., 1.)
        modulated = sources * (1. + gain * response[:, :, None])
        difference = torch.exp(-sources.sum(1)) - torch.exp(-modulated.sum(1))
        delta = difference * F.softplus(self.anticipation.raw_brake_gain) * F.softplus(self.raw_brake)
        neural["motor_base_inhibition"] = neural["motor_base_inhibition"] + delta
        neural["motor_inhibition"] = neural["motor_inhibition"] + delta
        neural["locomotor_populations"] = neural["locomotor_populations"] * torch.exp(-delta)
        neural.update(track_keys=history[0], object_approach=history[1], object_background=history[2], object_motion_contrast=contrast,
                     object_response=response, motion_inhibition_change=delta)
        return mean, value, (*updated, *history), neural

    def budget(self):
        result = super().budget()
        result["dynamic_scalars"] += 3 * self.p.object_slots
        result["learning"] = "Two sensory memories per active track and one shared learned motor gain."
        return result


class FlyObjectTurnNetwork(FlyObjectMotionNetwork):
    """Couple the same local onset to the existing bilateral turn readout."""
    architecture = "fly_circuit_v29_turn"

    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.onset_turn_gain = nn.Parameter(torch.zeros(()))

    def features(self, ego, objects):
        features, neural = super().features(ego, objects)
        xy = objects[:, :, :2]
        bearing_sine = xy[:, :, 1] / xy.norm(dim=-1).clamp_min(1e-6)
        return torch.cat((features, bearing_sine[:, None].expand(-1, 2, -1)), dim=-1), neural

    def dynamics(self, features, state, dt=None, with_value=True, **options):
        slots = self.p.object_slots
        mean, value, updated, neural = super().dynamics(features[:, :, :-slots].contiguous(), state,
                                                         dt, with_value, **options)
        side = features[:, 0, -slots:]
        difference = -self.onset_turn_gain * (side * neural["object_response"]).sum(-1).tanh()
        turn = mean[:, 1] + difference
        neural.update(turn_intent=turn, onset_turn_change=difference)
        return torch.stack((mean[:, 0], turn), -1), value, updated, neural


class FlyCrossingPaceNetwork(FlyObjectMotionNetwork):
    """A moving track can support ongoing forward travel when slowing leaves the body in its crossing."""
    architecture = "fly_circuit_v30"
    compare_forward = False
    retain_need = False

    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.pace_gain = nn.Parameter(torch.zeros(()))
        self.register_buffer("crossing_scale",torch.ones(()))

    def crossing_geometry(self, objects):
        velocity = objects[...,2:4] * 1.2
        center = objects[...,:2] * 4.
        if self.p.raw_tracks:
            center = center + velocity * (2.*objects[...,5:6])
        # Evaluate a transverse encounter in the current body frame within the inherited horizon.
        y, vy = center[...,1], velocity[...,1]
        horizon = F.softplus(self.anticipation.raw_horizon)
        t = torch.minimum((-y*vy / vy.square().clamp_min(1e-8)).clamp_min(0.),horizon)
        future = center + velocity*t[...,None]
        angle = .5*torch.atan2(objects[...,10],objects[...,11]+(objects[...,7]==0))
        c,s = angle.cos().abs(),angle.sin().abs()
        a,b = objects[...,8],objects[...,9]
        extent = torch.stack((a*c+b*s,a*s+b*c),-1) + F.softplus(self.raw_body_extent)
        width = F.softplus(self.anticipation.raw_width)
        scale = extent + width
        lateral_now = torch.exp(-.5*(y/scale[...,1]).square())
        lateral_then = torch.exp(-.5*(future[...,1]/scale[...,1]).square())
        overlap_if_still = torch.exp(-.5*(future[...,0]/scale[...,0]).square())
        far_edge = future[...,0]+extent[...,0]
        room_ahead = (self.p.forward_limit_mps*t - future[...,0] - extent[...,0]) / width[0]
        evidence = (lateral_then-lateral_now).clamp_min(0.) * overlap_if_still * room_ahead.sigmoid() * objects[...,7]
        return evidence,t,far_edge

    def crossing_evidence(self, objects):
        return self.crossing_geometry(objects)[0]

    def features(self, ego, objects):
        features, neural = super().features(ego,objects)
        cue,t,edge = self.crossing_geometry(objects)
        neural["crossing_evidence"] = cue
        fields = torch.cat((cue,t,edge),-1) if self.compare_forward else cue
        return torch.cat((features,fields[:,None].expand(-1,2,-1)),-1),neural

    def pace_activity(self, neural):
        return smooth_fraction(neural["object_motion_contrast"],*self.contrast_range)

    def dynamics(self, features, state, dt=None, with_value=True, **options):
        slots = self.p.object_slots
        width = 3*slots if self.compare_forward else slots
        parent = features[:,:,:-width].contiguous()
        inherited_state = state[:-1] if self.retain_need else state
        mean,value,updated,neural = super().dynamics(parent,inherited_state,dt,with_value,**options)
        context = features[:,0,-width:]
        cue = smooth_fraction(context[:,:slots],0.,self.crossing_scale)
        recruitment = cue*self.pace_activity(neural)
        fields = parent[:,0,-4*slots:].reshape(len(parent),slots,4)
        if self.compare_forward:
            # Decode the current policy mean before this connection, without advancing state or sampling again.
            native = self.motor_command(mean,dict(neural))[:,0]
            shortfall = context[:,2*slots:]-native[:,None]*context[:,slots:2*slots]
            need = smooth_fraction(shortfall,0.,F.softplus(self.anticipation.raw_width)[0])
            if self.retain_need:
                need = retained_crossing_need(fields[...,0],state[4],state[-1],need,recruitment)
                updated = (*updated,need)
                neural["crossing_need"] = need
            recruitment = recruitment*need
            neural.update(pace_native_forward=native,crossing_shortfall_m=shortfall)
        forward_sources = fields[...,2]*(1.+self.motion_brake_change.clamp(-1.,1.)*neural["object_response"])
        local = forward_sources*recruitment
        gain = self.pace_gain.clamp(0.,2.)
        remaining = forward_sources - gain.clamp(max=1.)*local
        brake_gain = F.softplus(self.anticipation.raw_brake_gain)*F.softplus(self.raw_brake)[0]
        delta = brake_gain*(torch.exp(-forward_sources.sum(1))-torch.exp(-remaining.sum(1)))
        correction = torch.stack((delta,torch.zeros_like(delta)),-1)
        neural["motor_base_inhibition"] = neural["motor_base_inhibition"]+correction
        neural["motor_inhibition"] = neural["motor_inhibition"]+correction
        neural["motion_inhibition_change"] = neural["motion_inhibition_change"]+correction
        support = (gain-1.).clamp_min(0.)*brake_gain*(-torch.expm1(-local.sum(1)))
        travel = mean[:,0]+support*mean[:,0].relu()
        drive = neural["goal_amplitude"]*travel-neural["velocity_feedback"]
        populations = .5*torch.stack((drive.abs()+drive,drive.abs()-drive),-1)
        neural["locomotor_populations"] = populations*torch.exp(-neural["motor_inhibition"])
        neural.update(travel_intent=travel, crossing_recruitment=recruitment, crossing_forward_support=support)
        return torch.stack((travel,mean[:,1]),-1),value,updated,neural

    def budget(self):
        result = super().budget()
        result["learning"] = "Per-track crossing evidence modulates its forward brake and supports positive travel intent."
        return result


class FlyNearCrossingPaceNetwork(FlyCrossingPaceNetwork):
    """Use v29's per-track approach and onset together to recruit the crossing response."""
    architecture = "fly_circuit_v30_near"

    def pace_activity(self, neural):
        return neural["object_response"]


class FlyCommandPaceNetwork(FlyNearCrossingPaceNetwork):
    """Support travel only while the current forward readout predicts insufficient crossing clearance."""
    architecture = "fly_circuit_v30_command"
    compare_forward = True


class FlyPersistentPaceNetwork(FlyCommandPaceNetwork):
    """Remember an observed forward shortfall for the same active crossing."""
    architecture = "fly_circuit_v30_persistent"
    retain_need = True
    recurrent_state_names = (*FlyObjectMotionNetwork.recurrent_state_names,"crossing_need")

    def initial(self, batch, device=None):
        parent = super().initial(batch,device)
        return (*parent,torch.zeros_like(parent[4]))

    def budget(self):
        result = super().budget()
        result["dynamic_scalars"] += self.p.object_slots
        return result


class FlyPassageResponseNetwork(FlyPersistentPaceNetwork):
    """Couple travel and orientation to clearance across a moving track's own path."""
    architecture = "fly_circuit_v31"

    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.passage_drive_gain = nn.Parameter(torch.zeros(()))
        self.passage_turn_gain = nn.Parameter(torch.zeros(()))

    def passage_geometry(self, objects):
        velocity = 1.2 * objects[..., 2:4]
        speed = velocity.norm(dim=-1)
        axis = velocity / speed[..., None].clamp_min(1e-6)
        normal = torch.stack((axis[..., 1].abs(), -axis[..., 0] * axis[..., 1].sign()), -1)
        center = 4. * objects[..., :2]
        if self.p.raw_tracks:
            center = center + velocity * (2. * objects[..., 5:6])
        angle = .5 * torch.atan2(objects[..., 10], objects[..., 11] + (objects[..., 7] == 0))
        c, s = angle.cos(), angle.sin()
        body = F.softplus(self.raw_body_extent)

        def half_extent(direction):
            x, y = direction.unbind(-1)
            obstacle = objects[..., 8] * (c*x + s*y).abs() + objects[..., 9] * (c*y - s*x).abs()
            return obstacle + body[0]*x.abs() + body[1]*y.abs()

        across = (center * normal).sum(-1)
        along = -(center * axis).sum(-1)
        return torch.stack((across, along, half_extent(normal), half_extent(axis), speed,
                            axis[..., 0], normal[..., 0], normal[..., 1]), -1)

    def features(self, ego, objects):
        parent, neural = super().features(ego, objects)
        geometry = self.passage_geometry(objects)
        fields = torch.cat((geometry, neural["object_brake_sources"][..., :1],
                            neural["motion_reliability"][..., None]), -1).flatten(1)
        return torch.cat((parent, fields[:, None].expand(-1, 2, -1)), -1), neural

    def passage_travel(self, native, activity):
        return native + self.passage_drive_gain.clamp_min(0.) * F.softplus(self.raw_advance) * activity

    def forward_withdrawal(self, fields, native, suppress_travel, suppress_turn):
        return suppress_travel

    def dynamics(self, features, state, dt=None, with_value=True, passage_suppression=None, **options):
        width = self.p.object_slots * 10
        mean, value, updated, neural = super().dynamics(
            features[..., :-width].contiguous(), state, dt, with_value, **options)
        fields = features[:, 0, -width:].reshape(len(features), self.p.object_slots, 10)
        across, along, span_n, span_u, speed, axis_x, normal_x, normal_y, source, moving = fields.unbind(-1)
        # When the inherited pace is too slow to clear a moving box, excite travel across
        # its measured path. The two spans include the projected box and the robot body.
        native = neural["pace_native_forward"][:, None]
        closing = speed - native*axis_x
        horizon = F.softplus(self.anticipation.raw_horizon)
        width_m = F.softplus(self.anticipation.raw_width)[0]
        entry = along - span_u
        t = torch.minimum((entry / closing.clamp_min(1e-6)).clamp_min(0.), horizon)
        far_edge = across + span_n
        shortfall = far_edge - native*normal_x*t

        def ramp(x):
            return smooth_fraction(x, 0., width_m)

        conflict = (ramp(shortfall) * ramp(far_edge) * ramp(width_m - (across - span_n))
                    * ramp(along + span_u) * ramp(horizon*closing - entry))
        approach = smooth_fraction(neural["object_approach"], self.approach_floor, 2.*self.approach_floor)
        activity = conflict * moving * normal_x * approach
        travel_activity = turn_activity = activity
        if passage_suppression is not None:
            suppress_travel, suppress_turn = passage_suppression
            suppress_travel = self.forward_withdrawal(fields,native,suppress_travel,suppress_turn)
            travel_activity = activity * (1. - suppress_travel)
            turn_activity = activity * (1. - suppress_turn)
        # Only release the residual dynamic brake of the same track after the v30 response.
        gain = self.passage_drive_gain.clamp_min(0.)
        residual = source * (1. + self.motion_brake_change.clamp(-1., 1.) * neural["object_response"])
        residual = residual * (1. - self.pace_gain.clamp(0., 1.) * neural["crossing_recruitment"])
        released = residual * (1. - gain.clamp(max=1.) * travel_activity)
        brake = F.softplus(self.raw_brake)[0] * F.softplus(self.anticipation.raw_brake_gain)
        delta = brake * ((-residual.sum(1)).exp() - (-released.sum(1)).exp())
        correction = torch.stack((delta, torch.zeros_like(delta)), -1)
        neural["motor_base_inhibition"] = neural["motor_base_inhibition"] + correction
        neural["motion_inhibition_change"] = neural["motion_inhibition_change"] + correction
        weights = travel_activity / travel_activity.sum(-1, keepdim=True).clamp_min(1.)
        travel = self.passage_travel(mean[:, 0], weights.sum(-1))
        if passage_suppression is not None:
            weights = turn_activity / turn_activity.sum(-1, keepdim=True).clamp_min(1.)
        turn = mean[:, 1] + self.passage_turn_gain * (weights * (normal_y - mean[:, 1:2])).sum(-1)
        drive = neural["goal_amplitude"]*travel - neural["velocity_feedback"]
        inhibition = neural["motor_base_inhibition"] + (
            F.softplus(self.raw_turn_brake) * (neural["goal_amplitude"]*turn).abs())[:, None]
        motor = .5*torch.stack((drive.abs()+drive, drive.abs()-drive), -1) * torch.exp(-inhibition)
        neural.update(passage_activity=activity, passage_shortfall_m=shortfall, passage_normal_y=normal_y,
                     travel_intent=travel, turn_intent=turn, travel_drive=drive,
                     motor_inhibition=inhibition, locomotor_populations=motor)
        return torch.stack((travel, turn), -1), value, updated, neural

    def budget(self):
        result = super().budget()
        result["learning"] = "Shared travel and bilateral turn gains respond to projected track and body clearance."
        return result


class FlyOpponentPassageNetwork(FlyPassageResponseNetwork):
    """A recruited passage response also receives the magnitude of opposing travel drive."""
    architecture = "fly_circuit_v31_opponent"

    def __init__(self, parameters=None):
        super().__init__(parameters)
        self.passage_opponent_gain = nn.Parameter(torch.zeros(()))

    def passage_travel(self, native, activity):
        base = super().passage_travel(native, activity)
        return base + self.passage_opponent_gain.clamp_min(0.) * (-native).relu() * activity


class FlyDirectionalContactNetwork(FlyOpponentPassageNetwork):
    """Preserve the orientation of a close surface in the body-sized local-goal field."""
    architecture = "fly_circuit_v32"
    use_margin_uncertainty = False

    def body_field(self, ego, objects):
        return body_directional_field(ego, objects, self.directions, F.softplus(self.raw_body_extent),
                                      boundaries=True, preserve_contact_direction=True,
                                      use_margin_uncertainty=self.use_margin_uncertainty)


class FlyConfidentContactNetwork(FlyDirectionalContactNetwork):
    """Scale outward sensory release with overlap depth relative to measured position uncertainty."""
    architecture = "fly_circuit_v32_confident"
    use_margin_uncertainty = True
