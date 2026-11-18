"""Causal credit learning must preserve the deployed biological actor."""
from dataclasses import asdict
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from common.experiment import save_json
from channel_competition.fly_navigation import FlyFrontalMotionNetwork
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.passage_learning import inherit_actor
from channel_competition.physical_learning import pack_rollouts,fit_critic
from channel_competition.spatial_training import advantages,collect,training_world,ppo_update
from tests import test_physical_likelihood


class GaussianFixture(torch.nn.Module):
    """Synthetic one-step policy isolates optimizer acceptance semantics."""
    def __init__(self):
        super().__init__()
        self.location=torch.nn.Parameter(torch.zeros(2))
        self.log_std=torch.nn.Parameter(torch.full((2,),-2.))
        self.critic=torch.nn.Linear(1,1)
        torch.nn.init.zeros_(self.critic.weight);torch.nn.init.zeros_(self.critic.bias)

    def features(self,ego,objects):return ego[:,None],{}

    def dynamics(self,features,state):
        return self.location.expand(len(features),-1),self.critic(features[:,0]).squeeze(-1),state,{}


class PassageLearningTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(1121)
        self.old=FlyFrontalMotionNetwork()
        payload=dict(architecture=self.old.architecture,parameters=asdict(self.old.p),model=self.old.state_dict())
        self.model=inherit_actor(payload)

    def sample(self,steps=33):
        generator=torch.Generator().manual_seed(1122)
        world=training_world(4,'cpu',generator,'static_sequence',None)
        return collect(self.model,world,steps,generator,intent_exploration='renewal')[0]

    def test_new_critic_preserves_actor_and_initial_value(self):
        data=self.sample()
        ego,objects=data['ego'][0],data['objects'][0]
        state=self.old.initial(len(ego))
        for t in (0,16,32):
            options=dict(intent=data['intent'][t],refresh=data['refresh'][t])
            old=self.old.policy(data['ego'][t],data['objects'][t],state,**options)
            new=self.model.policy(data['ego'][t],data['objects'][t],state,**options)
            torch.testing.assert_close(new[0],old[0],rtol=0,atol=0)
            torch.testing.assert_close(new[1],old[1],rtol=0,atol=0)
            for a,b in zip(new[2],old[2]):torch.testing.assert_close(a,b,rtol=0,atol=0)
            state=old[2]
        restored=model_from_checkpoint(dict(architecture=self.model.architecture,
            parameters=asdict(self.model.p),model=self.model.state_dict()))
        self.assertEqual(restored.budget()['deployment_parameters'],self.old.budget()['deployment_parameters'])

    def test_value_precedes_choices_and_does_not_train_actor(self):
        data=self.sample(2);ego,objects=data['ego'][0],data['objects'][0]
        state=self.model.initial(len(ego))
        a=self.model.policy(ego,objects,state,intent=torch.ones(4,1),refresh=torch.ones(4,1))[1]
        b=self.model.policy(ego,objects,state,intent=-torch.ones(4,1),refresh=torch.ones(4,1))[1]
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        a.sum().backward()
        self.assertTrue(all(p.grad is None for n,p in self.model.named_parameters() if not n.startswith('critic.')))

    def test_episode_weights_and_distance_scale(self):
        helper=test_physical_likelihood.PhysicalLikelihoodTests()
        with TemporaryDirectory() as temp:
            root=Path(temp);a=root/'a';b=root/'b';a.mkdir();b.mkdir()
            model,row,trace=helper.make_record(a)
            _,other,_=helper.make_record(b)
            # Synthetic positions with the same fractional task progress.
            with np.load(other['source']) as arrays:values={k:arrays[k] for k in arrays.files}
            values['pose'][:,:2]*=2;np.savez(other['source'],**values)
            other['spec']['goal']=[10.,0.,0.]
            data,_=pack_rollouts(model,[row,other],credit_mode='episode')
            torch.testing.assert_close(data['loss_weight'].sum(0),torch.ones(2))
            self.assertFalse(data['loss_weight'][~data['valid']].any())
            torch.testing.assert_close(data['reward'][:,0],data['reward'][:,1])
            # Unequal durations must not make the longer attempt weigh more.
            trace=trace[:1];save_json(Path(row['controller']['trace']),trace)
            row['elapsed_s']=.1
            mixed,_=pack_rollouts(model,[row,other],credit_mode='episode')
            torch.testing.assert_close(mixed['loss_weight'].sum(0),torch.ones(2))

    def test_critic_fit_improves_returns_without_actor_changes_then_ppo_runs(self):
        data=self.sample()
        data['done'][-2,0]=True
        data['valid'][-1,0]=False
        valid=data['valid']
        data['loss_weight']=valid.float()/valid.sum(0)[None]
        old_values=data['value'].clone()
        old_log_prob=data['log_prob'].clone()
        _,original_returns=advantages(data['reward'],old_values,data['done'],valid)
        before={n:p.detach().clone() for n,p in self.model.named_parameters() if not n.startswith('critic.')}
        optimizer=torch.optim.Adam(self.model.parameters(),lr=.001)
        result=fit_critic(self.model,optimizer,data,16,torch.Generator().manual_seed(1123),refresh_baseline=True)
        self.assertLess(result['value_fit_after']['mse'],result['value_fit_before']['mse'])
        self.assertGreater(result['mean_absolute_baseline_change'],0.)
        with torch.no_grad():
            _,expected,_,_=self.model.policy(data['ego'][valid],data['objects'][valid],
                tuple(s[valid] for s in data['states']),intent=data['intent'][valid],refresh=data['refresh'][valid])
        torch.testing.assert_close(data['value'][valid],expected)
        self.assertTrue(torch.equal(data['value'][~valid],old_values[~valid]))
        self.assertTrue(torch.equal(data['log_prob'],old_log_prob))
        _,new_returns=advantages(data['reward'],data['value'],data['done'],valid)
        torch.testing.assert_close(new_returns[valid],original_returns[valid])
        for n,p in self.model.named_parameters():
            if n in before:torch.testing.assert_close(p,before[n],rtol=0,atol=0)
        result=ppo_update(self.model,optimizer,data,torch.Generator().manual_seed(1124),epochs=1)
        self.assertEqual(result['optimizer_steps'],1)

    def gaussian_update(self,rate,backtracks):
        model=GaussianFixture();optimizer=torch.optim.Adam(model.parameters(),lr=rate)
        # Existing moments must also be restored when a trial is rejected.
        model.location.sum().backward();optimizer.step();optimizer.zero_grad(set_to_none=True)
        latent=model.location.detach()[None]+torch.tensor([[-.2,0.],[-.1,0.],[.1,0.],[.2,0.]])
        data=dict(ego=torch.ones(1,4,1),objects=torch.zeros(1,4,1,1),states=(torch.zeros(1,4,1),),
            latent=latent[None],log_prob=torch.distributions.Normal(model.location.detach(),model.log_std.detach().exp()).log_prob(latent).sum(-1)[None],
            value=torch.zeros(1,4),reward=torch.tensor([[-1.,-.5,.5,1.]]),
            done=torch.ones(1,4,dtype=torch.bool),valid=torch.ones(1,4,dtype=torch.bool))
        before=deepcopy(model.state_dict());opt_before=deepcopy(optimizer.state_dict())
        result=ppo_update(model,optimizer,data,torch.Generator().manual_seed(4),window=1,epochs=1,max_backtracks=backtracks)
        return model,optimizer,data,before,opt_before,result

    def test_post_update_kl_retries_preserve_adam_moments(self):
        model,optimizer,data,before,opt_before,result=self.gaussian_update(.1,5)
        self.assertGreater(result['rejected_optimizer_attempts'],0)
        self.assertEqual(result['optimizer_steps'],1)
        self.assertLessEqual(result['last_approximate_kl'],.03)
        control=GaussianFixture();control.load_state_dict(before)
        control_opt=torch.optim.Adam(control.parameters(),lr=.1);control_opt.load_state_dict(opt_before)
        for group in control_opt.param_groups:group['lr']*=.5**result['rejected_optimizer_attempts']
        ppo_update(control,control_opt,data,torch.Generator().manual_seed(4),window=1,epochs=1,max_backtracks=0)
        for a,b in zip(model.parameters(),control.parameters()):torch.testing.assert_close(a,b,atol=0,rtol=0)
        for key,value in optimizer.state[model.location].items():
            torch.testing.assert_close(value,control_opt.state[control.location][key],atol=0,rtol=0)
        self.assertEqual(optimizer.param_groups[0]['lr'],.1)

    def test_exhausted_retries_restore_parameters_and_optimizer(self):
        model,optimizer,data,before,opt_before,result=self.gaussian_update(10.,1)
        self.assertEqual(result['optimizer_steps'],0)
        self.assertEqual(result['optimizer_attempts'],2)
        self.assertTrue(result['stopped_on_kl'])
        for name,value in model.state_dict().items():torch.testing.assert_close(value,before[name],atol=0,rtol=0)
        for index,values in optimizer.state_dict()['state'].items():
            for key,value in values.items():torch.testing.assert_close(value,opt_before['state'][index][key],atol=0,rtol=0)


if __name__=='__main__':unittest.main()
