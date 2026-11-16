"""Motion-information regressions, not claims of navigation capability."""
import unittest
import torch
from channel_competition.bio_navigation import BioParameters,encode_observation,model_from_checkpoint
from channel_competition.fly_navigation import FlyLocalGoalNetwork,FlyPredictiveNavigationNetwork,FlyIntendedMotionNetwork,FlyMotionDirectionNetwork
from dataclasses import asdict


def observation(position,velocity):
    objects=torch.zeros(1,8,11)
    objects[0,0]=torch.tensor([*position,*velocity,.35,.14,.02,1.,.22,.28,0.])
    return encode_observation(torch.zeros(1,3),torch.tensor([[.6,0.]]),torch.tensor([[8.,0.,0.]]),
        torch.tensor([[-2.,12.,-4.,4.]]),objects,torch.tensor([[.6,0.]]),torch.tensor([.05]),True,True,3)


class MotionAnticipationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(71)
        self.model=FlyPredictiveNavigationNetwork(BioParameters(object_slots=8))

    @torch.no_grad()
    def test_approaching_and_receding_constant_bearing_separate(self):
        ego,a=observation((1.8,0.),(-.4,0.));_,b=observation((1.8,0.),(.4,0.))
        _,near=self.model.features(ego,a);_,away=self.model.features(ego,b)
        self.assertGreater(float(near['anticipated_brake'][0,0]),float(away['anticipated_brake'][0,0])+.15)
        _,noise=observation((1.8,0.),(.1,0.))
        _,noisy=self.model.features(ego,noise)
        self.assertLess(float(noisy['motion_reliability'][0,0]),.01)

    def test_crossing_velocity_reaches_local_goal_and_has_gradients(self):
        ego,a=observation((1.8,1.),(0.,-.55));_,b=observation((1.8,1.),(0.,.55))
        state=self.model.initial(1);intent=torch.zeros(1,1)
        ma,_,_,na=self.model.policy(ego,a,state,intent=intent)
        _,_,_,nb=self.model.policy(ego,b,state,intent=intent)
        self.assertGreater(float((na['local_goal_direction']-nb['local_goal_direction']).abs().max().detach()),.05)
        self.model.motor_command(ma,na).sum().backward()
        for p in self.model.anticipation.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(float(self.model.anticipation.raw_horizon.grad.abs()),1e-5)

    @torch.no_grad()
    def test_stationary_inputs_preserve_parent_and_checkpoint(self):
        parent=FlyLocalGoalNetwork(self.model.p)
        parent.load_state_dict({k:v for k,v in self.model.state_dict().items() if not k.startswith('anticipation.')})
        ego,o=observation((1.8,1.),(0.,0.));state=self.model.initial(1)
        options=dict(intent=torch.tensor([[.2]]),with_value=False)
        m,_,_,n=self.model.policy(ego,o,state,**options)
        pm,_,_,pn=parent.policy(ego,o,state,**options)
        torch.testing.assert_close(self.model.motor_command(m,n),parent.motor_command(pm,pn))
        payload=dict(architecture=self.model.architecture,parameters=asdict(self.model.p),model=self.model.state_dict())
        loaded=model_from_checkpoint(payload)
        lm,_,_,ln=loaded.policy(ego,o,state,**options)
        torch.testing.assert_close(loaded.motor_command(lm,ln),self.model.motor_command(m,n))

    @torch.no_grad()
    def test_yielding_does_not_erase_intended_motion_risk(self):
        model=FlyIntendedMotionNetwork(self.model.p)
        ego,objects=observation((1.1,.8),(0.,-.4))
        stopped=ego.clone();stopped[:,4]=0.
        _,moving=model.features(ego,objects);_,held=model.features(stopped,objects)
        torch.testing.assert_close(moving['anticipated_brake'],held['anticipated_brake'])
        self.assertGreater(float(held['anticipated_brake'][0,0]),.1)

    def test_signed_motion_changes_bypass_side_and_reflects(self):
        model=FlyMotionDirectionNetwork(self.model.p)
        state=model.state_dict();state.update(self.model.state_dict());model.load_state_dict(state)
        ego,o=observation((1.4,.6),(0.,-.4));_,mirror=observation((1.4,-.6),(0.,.4))
        options=dict(intent=torch.zeros(1,1),with_value=False)
        mean,_,_,n=model.policy(ego,o,model.initial(1),**options)
        _,_,_,prior=self.model.policy(ego,o,self.model.initial(1),**options)
        _,_,_,reflected=model.policy(ego,mirror,model.initial(1),**options)
        self.assertGreater(float((n['local_goal_direction'][:,1]-prior['local_goal_direction'][:,1]).detach()),.05)
        torch.testing.assert_close(n['local_goal_direction']*torch.tensor([[1.,-1.]]),reflected['local_goal_direction'])
        model.motor_command(mean,n).sum().backward()
        self.assertTrue(torch.isfinite(model.raw_motion_goal.grad))
        self.assertGreater(float(model.raw_motion_goal.grad.abs()),1e-5)

    @torch.no_grad()
    def test_signed_motion_stationary_equivalence_and_reload(self):
        model=FlyMotionDirectionNetwork(self.model.p)
        state=model.state_dict();state.update(self.model.state_dict());model.load_state_dict(state)
        ego,o=observation((1.4,.6),(0.,0.));options=dict(intent=torch.tensor([[.2]]),with_value=False)
        mean,_,_,n=model.policy(ego,o,model.initial(1),**options)
        prior,_,_,pn=self.model.policy(ego,o,self.model.initial(1),**options)
        command=model.motor_command(mean,n)
        torch.testing.assert_close(command,self.model.motor_command(prior,pn))
        loaded=model_from_checkpoint(dict(architecture=model.architecture,parameters=asdict(model.p),model=model.state_dict()))
        m,_,_,ln=loaded.policy(ego,o,loaded.initial(1),**options)
        torch.testing.assert_close(command,loaded.motor_command(m,ln))


if __name__=='__main__':unittest.main()
