"""Temporal sensory ordering and inherited neural action/learning contracts."""
import unittest
from dataclasses import asdict
import torch
from channel_competition.bio_navigation import BioParameters,model_from_checkpoint,neural_motor_command
from channel_competition.fly_navigation import FlyFrontalMotionNetwork,FlyTemporalRiskNetwork,MotionAnticipation


class TemporalRiskTests(unittest.TestCase):
    def inputs(self):
        ego=torch.zeros(2,13);ego[:,0]=1.;ego[:,3]=1.;ego[:,4]=.6;ego[:,9:]=1.
        objects=torch.zeros(2,8,12)
        objects[:,0]=torch.tensor([.45,.18,-.35,-.4,.3,0.,.03,1.,.22,.28,0.,1.])
        return ego,objects

    def test_preserves_order_lost_by_temporal_max(self):
        model=FlyFrontalMotionNetwork(BioParameters(object_slots=8))
        ego,objects=self.inputs();ego[:,4]=0.
        objects[0,0,0:4]=torch.tensor([.5,.025,0.,.4/1.2])
        objects[1,0,0:4]=torch.tensor([.5,.225,0.,-.4/1.2])
        field,_,record=MotionAnticipation()(ego,objects,model.directions)
        torch.testing.assert_close(field[0],field[1],atol=1e-6,rtol=1e-5)
        temporal=record['anticipated_temporal_columns']
        torch.testing.assert_close(temporal[0,0],temporal[1,1],atol=1e-6,rtol=1e-5)
        self.assertGreater(float((temporal[0]-temporal[1]).abs().max().detach()),.01)

    def test_zero_mixture_recovers_inherited_command_and_brake(self):
        p=BioParameters(object_slots=8)
        old=FlyFrontalMotionNetwork(p);new=FlyTemporalRiskNetwork(p)
        new.load_state_dict(old.state_dict(),strict=False)
        with torch.no_grad():new.raw_temporal_mix.fill_(-100.)
        ego,objects=self.inputs();intent=torch.full((2,1),.3);refresh=torch.zeros(2,1)
        a=old.policy(ego,objects,old.initial(2),intent=intent,refresh=refresh)
        b=new.policy(ego,objects,new.initial(2),intent=intent,refresh=refresh)
        torch.testing.assert_close(neural_motor_command(old,a[0],a[3]),neural_motor_command(new,b[0],b[3]))
        torch.testing.assert_close(a[3]['directional_brake'],b[3]['directional_brake'])

    def test_gradient_checkpoint_and_recurrent_ppo(self):
        from channel_competition.bio_training import sample_world
        from channel_competition.spatial_training import collect,ppo_update
        model=FlyTemporalRiskNetwork(BioParameters(object_slots=8))
        ego,objects=self.inputs()
        mean,_,_,neural=model.policy(ego,objects,model.initial(2),intent=torch.ones(2,1),refresh=torch.ones(2,1))
        neural_motor_command(model,mean,neural).sum().backward()
        self.assertTrue(torch.isfinite(model.raw_temporal_mix.grad))
        self.assertGreater(float(model.raw_temporal_mix.grad.abs()),1e-8)
        restored=model_from_checkpoint(dict(architecture=model.architecture,parameters=asdict(model.p),model=model.state_dict()))
        torch.testing.assert_close(restored.raw_temporal_mix,model.raw_temporal_mix)
        generator=torch.Generator().manual_seed(18)
        world=sample_world(2,'cpu',generator,'motor')
        data,_=collect(restored,world,33,generator,intent_exploration='renewal')
        result=ppo_update(restored,torch.optim.Adam(restored.parameters(),lr=1e-4),data,generator,epochs=1)
        self.assertGreater(result['optimizer_steps'],0)


if __name__=='__main__':unittest.main()
