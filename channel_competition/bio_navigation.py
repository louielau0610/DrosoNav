"""Direct hDeltaK/PFG-inspired navigation, with no public planning decision.

The split recurrence, unequal synaptic time scales and disinhibitory writing
follow the computational motif of Lanz et al., Nature 2026. Sensory encoding,
motor decoding and the robot objective are trainable engineering extensions;
these are not measured MaleCNS weights. There is no route ranker, feasibility
mask, safety override, terminal tracker, PFL or PI in this navigation branch.
"""
from dataclasses import asdict, dataclass
import math
import numpy as np
import torch
from torch import nn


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


def checkpoint_parameters(payload):
    return BioParameters(**payload['parameters'])


EGO_FEATURES = ('goal_x', 'goal_y', 'sin_heading', 'cos_heading', 'forward_speed',
                'yaw_rate', 'previous_forward', 'previous_turn', 'heading_std',
                'left_boundary', 'right_boundary', 'back_boundary', 'front_boundary')
OBJECT_FEATURES = ('relative_x', 'relative_y', 'velocity_x', 'velocity_y',
                   'radius', 'age', 'position_std', 'present')


def encode_observation(pose, twist, goal, limits, objects, previous, heading_std, multiscale_goal=False):
    """Coordinate/scale conversion only. Objects are causal track estimates.

    Batched tensors; objects are [world x,y,vx,vy,radius,age,std,present].
    Positions and velocities use the goal-heading frame. Map boundaries are
    axis-aligned world distances. No action or risk is computed.
    """
    c, s = goal[:, 2].cos(), goal[:, 2].sin()
    def rotate(v):
        return torch.stack((v[..., 0]*c[:, None]+v[..., 1]*s[:, None],
                            -v[..., 0]*s[:, None]+v[..., 1]*c[:, None]), -1)
    delta = rotate((goal[:, :2]-pose[:, :2])[:, None])[:, 0]
    scaled_goal = torch.asinh(delta/.1)/3. if multiscale_goal else delta/torch.tensor([8.,4.],device=delta.device)
    heading = pose[:, 2]-goal[:, 2]
    ego = torch.stack((scaled_goal[:, 0], scaled_goal[:, 1], heading.sin(), heading.cos(),
        twist[:, 0]/.75, twist[:, 1]/1.1, previous[:, 0]/.75, previous[:, 1]/1.1,
        heading_std, (limits[:, 3]-pose[:, 1])/3., (pose[:, 1]-limits[:, 2])/3.,
        (pose[:, 0]-limits[:, 0])/10., (limits[:, 1]-pose[:, 0])/10.), -1)
    relative = rotate(objects[..., :2]-pose[:, None, :2])/4.
    velocity = rotate(objects[..., 2:4])/1.2
    obj = torch.cat((relative, velocity, objects[..., 4:5], objects[..., 5:6]/2.,
                     objects[..., 6:8]), -1)
    obj = obj*objects[..., 7:8]
    return ego.clamp(-4., 4.), obj.clamp(-4., 4.)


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
        self.object_encoder = nn.Sequential(nn.Linear(len(OBJECT_FEATURES), 32), nn.Tanh(), nn.Linear(32, 24), nn.Tanh())
        self.encoder = nn.Sequential(nn.Linear(len(EGO_FEATURES)+24, hidden), nn.Tanh(), nn.Linear(hidden, 2*n))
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
        context = (self.object_encoder(objects)*objects[..., 7:8]).sum(1)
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
        p_input=input_gain*drive+recurrence*(sh@self.kernel.T)-lateral*si
        if self.p.activation=='rectified':
            target_h=h_input.clamp(0.,1.);target_p=p_input.clamp(0.,1.)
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
        activity = r[:, :2*n]
        raw = self.decoder(activity)
        # These are output ranges of motor neurons, not a separate action veto.
        span = self.p.forward_limit_mps+self.p.reverse_limit_mps
        center = (self.p.forward_limit_mps-self.p.reverse_limit_mps)/2.
        request = torch.stack((center+span/2.*raw[:, 0].tanh(),
                               self.p.turn_limit_rps*raw[:, 1].tanh()), -1)
        motor = motor+(1.-torch.exp(-dt/motor_tau))*(request-motor)
        return motor, (r, rise, syn, motor), dict(H=r[:, :n], P=r[:, n:2*n],
            inhibition=r[:, -1], release=gate, raw_command=request)

    def budget(self):
        return dict(parameters=asdict(self.p), trainable_parameters=sum(v.numel() for v in self.parameters()),
            dynamic_scalars=3*(2*self.p.units+1)+2, fixed_kernel_scalars=self.kernel.numel(),
            authority='direct forward/yaw command; no public planner, candidate mask, PFL, PI or terminal controller',
            biology='hDeltaK/PFG-inspired split recurrence; robot encoders/readout learned, not MaleCNS reconstruction')


class BioNavigator:
    """Simulation adapter. All conditional labels below are reporting only."""
    direct_motor = True

    def __init__(self, course, checkpoint, intervention=None):
        torch.set_num_threads(1)
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.model = SplitNavigationNetwork(checkpoint_parameters(payload)).eval()
        self.model.load_state_dict(payload['model'])
        self.training = payload.get('training', {})
        self.course, self.checkpoint, self.intervention = course, str(checkpoint), intervention
        self.state = self.model.initial(1)
        self.previous = np.zeros(2)
        self.last_step = None
        self.trace = []
        self.update_steps = round(self.model.p.step_s/.02)
        self.mode, self.switches, self.updates = 0, 0, 0

    def observation(self, pose, twist, variance, tracks, step):
        objects = np.zeros((self.model.p.object_slots, 8), dtype=np.float32)
        observed = []
        for identity, track in tracks.tracks.items():
            age = max(0., (step-track['step'])*.02)
            x,cov = (track['x'],track['p']) if self.model.p.raw_tracks else tracks.predict(track,age)
            observed.append((np.linalg.norm(x[:2]-pose[:2]), identity, x, age, cov, track['radius']))
        selected = sorted(observed, key=lambda q:q[0])[:len(objects)]
        self.slot_identities = [item[1] for item in selected]
        for j, (_, _, x, age, cov, radius) in enumerate(selected):
            objects[j] = [*x[:4], radius, age, np.sqrt(max(0., np.linalg.eigvalsh(cov[:2,:2])[-1])), 1.]
        def tensor(x):return torch.as_tensor(np.asarray(x), dtype=torch.float32)[None]
        return encode_observation(tensor(pose), tensor(twist), tensor(self.course.goal),
            tensor(self.course.limits), tensor(objects), tensor(self.previous), tensor(np.sqrt(variance)).reshape(1),self.model.p.multiscale_goal)

    @torch.no_grad()
    def command(self, pose, twist, variance, tracks, step):
        if self.last_step is None or step-self.last_step >= self.update_steps:
            ego, objects = self.observation(pose, twist, variance, tracks, step)
            dt = self.model.p.step_s if self.last_step is None else (step-self.last_step)*.02
            command, self.state, neural = self.model.step(ego, objects, self.state, dt, self.intervention)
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
                    neural_updates=self.updates, public_planner_calls=0)
