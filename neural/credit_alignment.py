"""Explicit engineering credit alignment, not a biological R-STDP identity.

Warm each valid segment's progress baseline from its first measured interval.
For motor credit, tag the magnitude of the preceding STDP eligibility with
the actual preceding yaw direction and the preceding PFL3 readout derivative.
Neither this local derivative nor STDP is a full recurrent-network gradient.
"""
import math
import numpy as np
from online_learning import OnlineLearning
from reward_ablation import components

def readout_derivative(rates,cx,goal_error=None):
    left=np.asarray(cx.to_left,dtype=float)*cx.has_dn
    right=np.asarray(cx.to_right,dtype=float)*cx.has_dn
    if left.sum()<=0 or right.sum()<=0:raise ValueError('Motor credit requires bilateral projections')
    left=left/left.sum();right=right/right.sum();a=np.asarray(rates)[cx.pfl3]
    if not np.isfinite(a).all() or np.any(a<0):raise ValueError('Invalid PFL3 activity')
    l=float(a@left);r=float(a@right);den=l+r+1.
    if goal_error is not None:return math.sin(goal_error)*(left+right)/(den*den)
    return ((left-right)*den-(l-r)*(left+right))/(den*den)

class AlignedLearning(OnlineLearning):
    def __init__(self,net,targets,weight_learning=True,speed_selection=False,reward_mode='combined',v_max=.22,w_max=1.,credit_mode='warm',cx=None,readout_mode='opponent'):
        if credit_mode not in ('warm','motor'):raise ValueError('Expected warm or motor credit')
        if reward_mode=='legacy' or speed_selection:raise ValueError('Corrected credit requires component reward and speed selection off')
        if credit_mode=='motor' and (cx is None or reward_mode not in ('turn','combined')):raise ValueError('Motor credit requires turn reward and CX projection')
        super().__init__(net,targets,weight_learning,False,reward_mode,v_max,w_max)
        if readout_mode not in ('opponent','goal_error','goal_current'):raise ValueError('Unknown readout mode')
        self.credit_mode=credit_mode;self.cx=cx;self.readout_mode=readout_mode;self.baseline_ready=False;self.pending_motor_gradient=None;self.warmups=0

    def clear(self):
        super().clear()
        self.baseline_ready=False;self.pending_motor_gradient=None

    def _gradient(self):
        if self.credit_mode!='motor':return None
        error=None
        if self.readout_mode in ('goal_error','goal_current'):
            if self.previous_turn is None:return np.zeros(len(self.base))
            h,target=self.previous_turn;error=math.atan2(math.sin(target-h),math.cos(target-h))
        activity=self.net.r
        if self.readout_mode=='goal_current':activity=np.maximum(self.net.I_readout,0.)/self.net.rheo
        g=readout_derivative(activity,self.cx,error)
        if self.readout_mode=='goal_current':g*=np.asarray(self.net.I_readout)[self.cx.pfl3]>0
        scale=max(float(np.max(abs(g))),1e-12)
        full=np.zeros(self.net.n);full[self.cx.pfl3]=g/scale
        return full[self.post]

    def _credit(self,event,yaw,gradient):
        c=event['components'];pending=event['pending']
        p=c['progress_modulation'] if self.reward_mode in ('progress','combined') else 0.
        t=c['turn_modulation'] if self.reward_mode in ('turn','combined') else 0.
        if self.credit_mode=='motor':
            tag=math.copysign(1.,yaw) if abs(yaw)>1e-10 else 0.
            motor=np.zeros_like(pending) if gradient is None else abs(pending)*tag*gradient
            return p*pending+t*motor
        return (p+t)*pending

    def _propose(self,old,credit,event):
        relative=(.001*event['modulation']*event['pending'] if self.credit_mode=='warm' else .001*credit)
        delta=np.clip(relative,-.001,.001)*self.base
        return np.clip(old+delta,.95*self.base,1.05*self.base)

    def feedback(self,now,distance,goal,safe,measured_speed,heading=None,desired=None):
        previous_turn=self.previous_turn;gradient=self.pending_motor_gradient
        warmup=False
        if safe and self.previous is not None and self.pending is not None and self.reward_mode in ('progress','combined'):
            t,d,key=self.previous;dt=now-t
            finite=np.isfinite([now,distance,measured_speed,*goal]).all()
            angular=self.reward_mode!='combined' or (heading is not None and desired is not None and np.isfinite([heading,desired]).all())
            if finite and angular and tuple(goal)==key and 0<dt<=.25 and not self.baseline_ready:
                self.memory=components(d,distance,dt,self.v_max,self.w_max,previous_turn,heading)['progress']
                self.baseline_ready=True;self.warmups+=1;warmup=True
        learning=self.weight_learning;record=getattr(self,'record_events',False)
        self.record_events=True;self.weight_learning=False
        try:result=super().feedback(now,distance,goal,safe,measured_speed,heading,desired)
        finally:self.weight_learning=learning;self.record_events=record
        event=self.credit_event
        if event is not None:
            yaw=0. if previous_turn is None or heading is None else math.atan2(math.sin(heading-previous_turn[0]),math.cos(heading-previous_turn[0]))
            credit=self._credit(event,yaw,gradient)
            if learning:
                old=self.net.W[self.pre,self.post];new=self._propose(old,credit,event)
                self.changed_steps+=int(np.any(new!=old));self.net.W[self.pre,self.post]=new
                if hasattr(self.net,'_csr'):
                    from scipy.sparse import csr_matrix
                    self.net._csr=csr_matrix(self.net.W.T)
            event.update(credit_mode=self.credit_mode,baseline_warmup=warmup,yaw_delta=yaw,
                         motor_gradient=None if gradient is None else gradient.copy(),credit_vector=credit.copy())
        self.pending_motor_gradient=self._gradient() if result['active'] else None
        result.update(credit_mode=self.credit_mode,baseline_ready=self.baseline_ready,baseline_warmup=warmup,warmups=self.warmups,**self.diagnostics())
        return result
