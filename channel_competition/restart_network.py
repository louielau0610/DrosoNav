"""Motion-specific motor adaptation for the intact v21 navigation circuit."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from channel_competition.fly_navigation import FlyBoundedPopulationNetwork


class FlyApproachResponseNetwork(FlyBoundedPopulationNetwork):
    """Sustained local approach activity scales the existing motion-induced motor inhibition."""
    architecture="fly_circuit_v26"
    recurrent_state_names=("fast","adaptation","sustained","intent","approach_memory")
    approach_tau_s=.30

    def __init__(self,parameters=None):
        super().__init__(parameters)
        self.motion_brake_change=nn.Parameter(torch.zeros(()))
        self.register_buffer("approach_floor",torch.tensor(.1))

    def initial(self,batch,device=None):
        state=super().initial(batch,device)
        return (*state,torch.zeros_like(state[3]))

    def features(self,ego,objects):
        features,neural=super().features(ego,objects)
        pair=neural["anticipated_brake"]
        return torch.cat((features,pair[:,None].expand(-1,2,-1)),-1),neural

    def approach(self,brake,previous,dt):
        retention=math.exp(-(self.p.step_s if dt is None else dt)/self.approach_tau_s)
        memory=previous*retention+brake.sum(-1,keepdim=True)*(1.-retention)
        fraction=((memory-self.approach_floor)/self.approach_floor).clamp(0.,1.)
        return memory,fraction.square()*(3.-2.*fraction)

    def dynamics(self,features,state,dt=None,with_value=True,**options):
        return self.approach_dynamics(features,state,dt,with_value,1.,options)

    def recruited_response(self,activity):
        return activity

    def approach_dynamics(self,features,state,dt,with_value,motion_onset,options):
        mean,value,updated,neural=super().dynamics(features[:,:,:-2].contiguous(),state[:4],dt,with_value,**options)
        brake=features[:,0,-2:]
        memory,activity=self.approach(brake,state[4],dt)
        # This is precisely the moving-object term already present in v21's motor inhibition.
        # The range preserves nonnegative moving inhibition even at maximum learned release.
        moving=brake*F.softplus(self.anticipation.raw_brake_gain)*F.softplus(self.raw_brake)
        response=self.recruited_response(activity*motion_onset)
        delta=self.motion_brake_change.clamp(-1.,1.)*response*moving
        neural["motor_base_inhibition"]=neural["motor_base_inhibition"]+delta
        neural["motor_inhibition"]=neural["motor_inhibition"]+delta
        neural["locomotor_populations"]=neural["locomotor_populations"]*torch.exp(-delta)
        neural.update(approach_memory=memory,approach_activity=activity,motion_response_activity=response,
                      motion_inhibition_change=delta)
        return mean,value,(*updated,memory),neural

    def budget(self):
        result=super().budget()
        result["dynamic_scalars"]+=1
        result["learning"]="One learned gain on the moving-object component of motor inhibition. Intact v21 directional, intention and static motor pathways."
        return result


class FlyMotionOnsetNetwork(FlyApproachResponseNetwork):
    """Modulate the local motor response when observed movement rises above its recent background."""
    architecture="fly_circuit_v27"
    recurrent_state_names=(*FlyApproachResponseNetwork.recurrent_state_names,"motion_background")
    background_tau_s=3.

    def __init__(self,parameters=None):
        super().__init__(parameters)
        self.register_buffer("contrast_range",torch.tensor([0.,1.]))

    def initial(self,batch,device=None):
        state=super().initial(batch,device)
        # A newly opened sensor stream has not yet observed a quiet interval.
        return (*state,torch.ones_like(state[3]))

    def features(self,ego,objects):
        features,neural=super().features(ego,objects)
        motion=neural["motion_reliability"].amax(-1)
        return torch.cat((features,motion[:,None,None].expand(-1,2,1)),-1),neural

    def motion_onset(self,current,previous,dt):
        retention=math.exp(-(self.p.step_s if dt is None else dt)/self.background_tau_s)
        background=retention*previous+(1.-retention)*current
        contrast=current-previous
        low,high=self.contrast_range.unbind()
        fraction=((contrast-low)/(high-low)).clamp(0.,1.)
        return background,contrast,fraction.square()*(3.-2.*fraction)

    def dynamics(self,features,state,dt=None,with_value=True,**options):
        background,contrast,onset=self.motion_onset(features[:,0,-1:],state[5],dt)
        mean,value,updated,neural=self.approach_dynamics(features[:,:,:-1],state[:5],dt,with_value,onset,options)
        neural.update(motion_background=background,motion_contrast=contrast,motion_onset=onset)
        return mean,value,(*updated,background),neural

    def budget(self):
        result=super().budget()
        result["dynamic_scalars"]+=1
        result["learning"]="The v21 motor's motion-induced inhibition adapts to near approaches following a rise in sensed motion. Sustained motion retains the parental braking below the fitted contrast floor."
        return result


class FlySelectiveOnsetNetwork(FlyMotionOnsetNetwork):
    """Recruit the motion synapse above the activity already seen on successful parental routes."""
    architecture="fly_circuit_v28"

    def __init__(self,parameters=None):
        super().__init__(parameters)
        self.register_buffer("recruitment_range",torch.tensor([0.,1.]))

    def recruited_response(self,activity):
        low,high=self.recruitment_range.unbind()
        fraction=((activity-low)/(high-low)).clamp(0.,1.)
        return fraction.square()*(3.-2.*fraction)

    def budget(self):
        result=super().budget()
        result["learning"]="The approach and motion-onset populations jointly recruit the motor response above a range fitted on parent-safe and recovered training routes."
        return result
