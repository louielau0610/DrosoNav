"""Pre-choice causality, backward compatibility and targeted learning."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from channel_competition.bio_navigation import BioNavigator,model_from_checkpoint
from channel_competition.fly_navigation import FlyBoundedPopulationNetwork
from channel_competition.intent_feedback import inherit
from channel_competition.physical_learning import training_optimizer
from channel_competition.spatial_training import collect,training_world,ppo_update


class IntentFeedbackTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(1125)
        self.old=FlyBoundedPopulationNetwork();self.model=inherit(self.old)

    def test_zero_connections_preserve_renewal_policy_and_checkpoint(self):
        ego=torch.randn(3,13)*.1;ego[:,0]=1.;ego[:,3]=1.
        objects=torch.zeros(3,8,12);state=self.old.initial(3)
        state[-1][:]=torch.tensor([[-1.],[0.],[1.]])
        results=[]
        for model in (self.old,self.model):
            result=model.policy(ego,objects,state,renewal=True,generator=torch.Generator().manual_seed(8))
            results.append(result)
        for k in ('intent','intent_target','intent_update','intent_log_prob'):
            torch.testing.assert_close(results[0][3][k],results[1][3][k],atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(results[0][0],results[1][0],atol=1e-6,rtol=1e-6)
        restored=model_from_checkpoint(dict(architecture=self.model.architecture,parameters=asdict(self.model.p),model=self.model.state_dict()))
        self.assertEqual(restored.budget()['deployment_parameters'],self.old.budget()['deployment_parameters']+16)

    def test_feedback_and_value_precede_new_choice(self):
        ego=torch.zeros(1,13);ego[:,0]=1.;ego[:,3]=1.;ego[:,4]=.6
        objects=torch.zeros(1,8,12);state=self.model.initial(1);state[-1][:]=.8
        with torch.no_grad():
            self.model.intent_target.weight[:,-8]=1.
            self.model.intent_timescale.weight[:,-8]=1.
        outputs=[self.model.policy(ego,objects,state,intent=torch.tensor([[z]]),refresh=torch.ones(1,1)) for z in (-1.,1.)]
        for k in ('intent_target','intent_update','intent_feedback'):
            torch.testing.assert_close(outputs[0][3][k],outputs[1][3][k])
        torch.testing.assert_close(outputs[0][1],outputs[1][1])
        features,_=self.model.features(ego,objects)
        before=self.model.intention_distribution(features,state)
        state[-1].mul_(-1.)
        after=self.model.intention_distribution(features,state)
        self.assertGreater(float((before[1]-after[1]).detach().abs()),.5)
        self.assertGreater(float((before[2]-after[2]).detach().abs()),.001)

    def test_targeted_ppo_learns_feedback_without_motor_parameter_changes(self):
        model=self.model;g=torch.Generator().manual_seed(1126)
        optimizer=training_optimizer(model,.2,'intent',10.)
        self.assertAlmostEqual(optimizer.param_groups[0]['lr'],.001)
        self.assertAlmostEqual(optimizer.param_groups[1]['lr'],.0003)
        frozen={k:v.clone() for k,v in model.state_dict().items() if not k.startswith(('intent_target.','intent_timescale.','critic.'))}
        world=training_world(4,'cpu',g,'static_sequence',None)
        data,_=collect(model,world,33,g,intent_exploration='renewal')
        for t in (0,31,32):
            mean,_,_,neural=model.policy(data['ego'][t],data['objects'][t],tuple(s[t] for s in data['states']),
                intent=data['intent'][t],refresh=data['refresh'][t])
            logp=model.motor_log_prob(mean,neural,data['latent'][t])+neural['intent_log_prob']
            torch.testing.assert_close(logp,data['log_prob'][t],atol=2e-5,rtol=2e-5)
        result=ppo_update(model,optimizer,data,g,epochs=1)
        self.assertGreater(result['optimizer_steps'],0)
        for head in (model.intent_target,model.intent_timescale):
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(float(head.weight.grad[:,-8:].abs().sum()),0.)
            self.assertGreater(float(head.weight[:,-8:].detach().abs().sum()),0.)
        for name,value in frozen.items():self.assertTrue(torch.equal(value,model.state_dict()[name]),name)

    def test_intent_seed_does_not_change_motor_stream(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt'
            torch.save(dict(architecture=self.model.architecture,parameters=asdict(self.model.p),model=self.model.state_dict()),path)
            a=BioNavigator(None,path,sampling_seed=17)
            b=BioNavigator(None,path,sampling_seed=17,intent_seed=23)
            self.assertEqual(a.intent_generator.initial_seed(),100020)
            self.assertEqual(b.intent_generator.initial_seed(),23)
            self.assertTrue(torch.equal(a.motor_generator.get_state(),b.motor_generator.get_state()))


if __name__=='__main__':unittest.main()
