"""Local dopamine-gated plasticity. NumPy only: no optimizer or backpropagation.

PPL1-01-inspired aversion is a modelling hypothesis. These KC/MBON supports are
synthetic; only the inherited LC4 source is connectome-grounded.
"""
import json
from pathlib import Path
import numpy as np
from research.flynav_v03.world import ACTIONS


def observation_vector(observation, context):
    """97 causal values: 4 LC4, 9 fixed L2, 16 validity, 64 image, 4 self/goal."""
    lc4=np.maximum(observation['lc4'],0)
    l2=np.maximum(observation['l2'],0)
    return np.concatenate([lc4/(1+lc4),l2/(1+l2),observation['valid'],
                           2*observation['image']-1,context]).astype(np.float64)


class DopamineMemory:
    """Two aversive modulator channels gate a synthetic sparse KC→MBON relay.

    Candidate actions condition the KC code; this is an engineered credit
    assignment device, not an anatomical claim about MBON11 motor outputs.
    """
    def __init__(self, config, seed=None):
        self.config=dict(config)
        self.seed=int(config['seed'] if seed is None else seed)
        self.rng=np.random.default_rng(self.seed)
        n=config['kc_units'];dim=97+len(ACTIONS)
        self.projection=np.zeros((n,dim))
        for j in range(n):
            indices=self.rng.choice(dim,size=config['fan_in'],replace=False)
            self.projection[j,indices]=self.rng.normal(0,1/np.sqrt(config['fan_in']),len(indices))
        # Each synthetic KC has one compartment target. No body IDs are invented.
        self.support=np.zeros((n,2),bool)
        self.support[np.arange(n),np.arange(n)%2]=True
        self.initial=self.support.astype(float)
        self.weights=self.initial.copy()
        self.reset_episode()

    def reset_episode(self):
        """Keep learned weights; clear eligibility and pending feedback at reset."""
        self.eligibility=np.zeros_like(self.weights)
        self.pending_seconds=0.
        self.total_dose=np.zeros(2)

    def encode(self, observation):
        dim=len(ACTIONS)
        inputs=np.concatenate([np.repeat(observation[None],dim,axis=0),np.eye(dim)],axis=1)
        drive=inputs@self.projection.T
        k=max(1,round(self.config['active_fraction']*drive.shape[1]))
        selected=np.argpartition(drive,-k,axis=1)[:,-k:]
        activity=np.zeros_like(drive)
        np.put_along_axis(activity,selected,1.,axis=1)
        return activity

    def readout(self, kc):
        counts=kc@self.support.astype(float)
        return np.divide(kc@self.weights,counts,out=np.ones_like(counts),where=counts>0)

    def decide(self, observation, explore=False):
        kc=self.encode(observation)
        mbon=self.readout(kc)
        # Both channels mean aversive learning; they do not mean left/right turn.
        penalty=(1-mbon).mean(axis=1)
        context=observation[-4:]
        bearing=np.arctan2(context[1],context[0])
        if self.config['goal_prior']:
            desired=np.clip(2*bearing,-1.2,1.2)
            prior=.6*ACTIONS[:,0]*max(np.cos(bearing),0)-.35*np.abs(ACTIONS[:,1]-desired)
            prior-=.1*(ACTIONS[:,0]<=0)
        else:
            prior=np.zeros(len(ACTIONS))
        score=prior-self.config['memory_gain']*penalty
        action=int(np.argmax(score))
        if explore and self.rng.random()<self.config['exploration_probability']:
            action=int(self.rng.integers(len(ACTIONS)))
        return action,dict(kc=kc[action].copy(),mbon=mbon[action].copy(),
                           all_mbon=mbon,scores=score,prior=prior,penalty=penalty)

    def trace(self, kc, post, dt):
        """Pre/post coactivity becomes an eligibility trace, before outcome arrives."""
        retention=np.exp(-dt/self.config['eligibility_seconds'])
        self.eligibility=retention*self.eligibility+(1-retention)*kc[:,None]*post[None,:]*self.support

    def event(self, aversive):
        """Schedule an abstract two-channel pulse; no action selection occurs here."""
        if aversive:
            self.pending_seconds=max(self.pending_seconds,self.config['pulse_seconds'])

    def update(self, dopamine, dt, plastic=True):
        """Local LTD: delta W = -eta * D * eligibility * dt, on existing support."""
        dopamine=np.asarray(dopamine,float)
        if dopamine.shape!=(2,) or np.any(dopamine<0):
            raise ValueError('This LTD model accepts two nonnegative aversive channels.')
        before=self.weights.copy()
        self.total_dose+=dopamine*dt
        if plastic:
            delta=-self.config['learning_rate']*self.eligibility*dopamine[None,:]*dt
            self.weights=np.where(self.support,
                np.clip(self.weights+delta,self.config['minimum_weight'],1.),0.)
        return float(np.linalg.norm(self.weights-before))

    def deliver(self, dt, plastic=True):
        """Exact pulse area even if dt does not divide pulse duration."""
        duration=min(dt,self.pending_seconds)
        dopamine=np.full(2,duration/dt)
        change=self.update(dopamine,dt,plastic)
        self.pending_seconds=max(0.,self.pending_seconds-duration)
        return dopamine,change

    def terminal_feedback(self, plastic=True, dt=.1):
        """Deliver the remaining terminal pulse once, without acting in a reset world."""
        change=0.
        while self.pending_seconds>0:
            duration=min(dt,self.pending_seconds)
            self.eligibility*=np.exp(-duration/self.config['eligibility_seconds'])
            _,delta=self.deliver(duration,plastic)
            change+=delta
        return change

    def save(self, path):
        np.savez_compressed(path,weights=self.weights,initial=self.initial,support=self.support,
            projection=self.projection,eligibility=self.eligibility,pending=np.array(self.pending_seconds),
            total_dose=self.total_dose,config=np.array(json.dumps(self.config)),seed=np.array(self.seed),
            random_state=np.array(json.dumps(self.rng.bit_generator.state)))

    @classmethod
    def load(cls,path):
        state=np.load(path,allow_pickle=False)
        obj=cls(json.loads(str(state['config'])),int(state['seed']))
        for name in ['weights','initial','support','projection','eligibility','total_dose']:
            setattr(obj,name,state[name].copy())
        obj.pending_seconds=float(state['pending'])
        obj.rng.bit_generator.state=json.loads(str(state['random_state']))
        return obj


def replay_controls(kc, post, dopamine, dt, config, seed, episode_starts=None):
    """Equal input/actions/dose replay. Time shift is an offline diagnostic only.

    All arms consume the same archived coactivity. Shifted dopamine is never
    available as a student observation. Dose is exactly matched within replay.
    """
    outputs={}
    starts=np.array([0] if episode_starts is None else episode_starts,dtype=int)
    ends=np.r_[starts[1:],len(dopamine)]
    shifted=dopamine.copy()
    for start,end in zip(starts,ends):
        shifted[start:end]=np.roll(dopamine[start:end],max(1,(end-start)//2),axis=0)
    for name in ['paired','frozen','no_dopamine','time_shifted','no_eligibility']:
        cfg=dict(config)
        if name=='no_eligibility':cfg['eligibility_seconds']=1e-9
        model=DopamineMemory(cfg,seed)
        stream=shifted if name=='time_shifted' else dopamine
        if name=='no_dopamine':stream=np.zeros_like(stream)
        for index,(pre,after,d) in enumerate(zip(kc,post,stream)):
            if index in starts:
                model.eligibility.fill(0.)
            model.trace(pre,after,dt)
            model.update(d,dt,plastic=name!='frozen')
        outputs[name]=model
    return outputs
