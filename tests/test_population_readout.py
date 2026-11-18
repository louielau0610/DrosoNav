"""Continuity and learning contracts for graded directional readout."""
from dataclasses import asdict
import unittest

import torch

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.fly_navigation import FlyContextValueNetwork,FlyPopulationReadoutNetwork,FlyBoundedPopulationNetwork
from channel_competition.spatial_training import collect,training_world,ppo_update


class PopulationReadoutTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(1123)
        self.old=FlyContextValueNetwork();self.model=FlyPopulationReadoutNetwork()
        self.model.load_state_dict(self.old.state_dict())

    def test_unambiguous_direction_and_zero_goal(self):
        ego=torch.zeros(3,13);ego[:,0]=1.;ego[:,3]=1.
        distance=(.1*torch.sinh(3.*ego[:,:2])).norm(dim=-1,keepdim=True)
        pop=torch.zeros(3,64);pop[torch.arange(3),torch.tensor([9,32,48])]=1.
        old=self.old.local_goal_readout(pop,ego,distance)
        new=self.model.local_goal_readout(pop,ego,distance)
        for a,b in zip(old,new):torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
        ego[:,:2]=0
        objects=torch.zeros(3,8,12)
        mean,_,_,neural=self.model.policy(ego,objects,self.model.initial(3),
            intent=torch.ones(3,1),refresh=torch.ones(3,1))
        command=self.model.motor_command(mean+10.,neural)
        torch.testing.assert_close(command,torch.zeros_like(command),atol=1e-6,rtol=0)

    def test_opposing_directions_do_not_amplify_small_mass_changes(self):
        ego=torch.zeros(1,13);ego[:,0]=1.;ego[:,3]=1.
        distance=(.1*torch.sinh(3.*ego[:,:2])).norm(dim=-1,keepdim=True)
        pop=torch.zeros(1,64);pop[0,0]=.5;pop[0,32]=.5
        def read(p):
            goal,_,_,alignment=self.model.local_goal_readout(p,ego,distance)
            return torch.cat((goal.flatten(),alignment))
        jac=torch.autograd.functional.jacobian(read,pop)
        self.assertTrue(torch.isfinite(jac).all());self.assertLess(float(jac.abs().max()),7.)
        perturb=torch.zeros_like(pop);perturb[0,0]=1e-5;perturb[0,32]=-1e-5
        self.assertLess(float((read(pop+perturb)-read(pop-perturb)).detach().abs().max()),1e-3)

    def test_checkpoint_joint_likelihood_and_ppo(self):
        model=self.model;g=torch.Generator().manual_seed(1124)
        restored=model_from_checkpoint(dict(architecture=model.architecture,parameters=asdict(model.p),model=model.state_dict()))
        extra=int(hasattr(model,'raw_population_floor'))
        self.assertEqual(restored.budget()['deployment_parameters'],self.old.budget()['deployment_parameters']+extra)
        world=training_world(4,'cpu',g,'static_sequence',None)
        data,_=collect(model,world,33,g,intent_exploration='renewal')
        for t in (0,31,32):
            state=tuple(s[t] for s in data['states'])
            mean,_,_,neural=restored.policy(data['ego'][t],data['objects'][t],state,
                intent=data['intent'][t],refresh=data['refresh'][t])
            logp=restored.motor_log_prob(mean,neural,data['latent'][t])+neural['intent_log_prob']
            torch.testing.assert_close(logp,data['log_prob'][t],atol=2e-5,rtol=2e-5)
        result=ppo_update(model,torch.optim.Adam(model.parameters(),lr=1e-4),data,g,epochs=1)
        self.assertGreater(result['optimizer_steps'],0)
        for name in ('raw_local_goal','raw_local_hazard','raw_local_choice','raw_local_spread'):
            grad=dict(model.named_parameters())[name].grad
            self.assertIsNotNone(grad);self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.abs().sum()),0.)
        if extra:
            grad=model.raw_population_floor.grad
            self.assertTrue(torch.isfinite(grad));self.assertGreater(float(grad.abs()),0.)


class BoundedPopulationTests(PopulationReadoutTests):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(1123)
        self.old=FlyContextValueNetwork();self.model=FlyBoundedPopulationNetwork()
        state=self.model.state_dict();state.update(self.old.state_dict());self.model.load_state_dict(state)


if __name__=='__main__':unittest.main()
