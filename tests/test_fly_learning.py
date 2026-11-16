"""Learning contracts for persistent intention, not navigation efficacy tests."""
from dataclasses import asdict
import unittest
import torch
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.bio_training import clearance,moving_objects
from channel_competition.fly_navigation import FlyIntentNetwork,FlyIntentCompetitionNetwork
from channel_competition.spatial_training import NavigationProxy,collect,ppo_update,training_world,LEARNING_SUBTASKS,random_streams


class FlyLearningTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(31)
        self.model=FlyIntentNetwork()

    def test_intention_density_matches_joint_gaussian(self):
        # An independent multivariate density checks the conditional probability
        # for a fixed synthetic context, including the nonstationary first step.
        model=self.model.double();n=model.p.units
        features=torch.zeros(1,2,4*n+8,dtype=torch.float64)
        state=tuple(s.double() for s in model.initial(1))
        samples=torch.tensor([.1,.3,-.2,.2,.4],dtype=torch.float64)
        logp=0.
        for sample in samples:
            distribution,_,_=model.intention_distribution(features,state)
            logp=logp+distribution.log_prob(sample).sum()
            state=(*state[:3],sample.reshape(1,1))
        rho=torch.exp(torch.tensor(-.1/1.8,dtype=torch.float64))
        index=torch.arange(1,6)
        covariance=model.intent_log_std.exp().square()*(rho**(index[:,None]-index[None]).abs()-rho**(index[:,None]+index[None]))
        joint=torch.distributions.MultivariateNormal(torch.zeros(5,dtype=torch.float64),covariance_matrix=covariance)
        torch.testing.assert_close(logp,joint.log_prob(samples))

    def test_joint_replay_crosses_window_and_updates_intention(self):
        generator=torch.Generator().manual_seed(41)
        world=training_world(8,'cpu',generator,'fly',None)
        data,_=collect(self.model,world,64,generator)
        self.assertEqual(len(data['states']),4)
        for start in (0,32):
            state=tuple(s[start] for s in data['states'])
            for t in range(start,start+32):
                mean,_,state,neural=self.model.policy(data['ego'][t],data['objects'][t],state,intent=data['intent'][t])
                logp=torch.distributions.Normal(mean,self.model.log_std.exp()).log_prob(data['latent'][t]).sum(-1)+neural['intent_log_prob']
                torch.testing.assert_close(logp,data['log_prob'][t])
        before=self.model.intent_target.weight.detach().clone()
        result=ppo_update(self.model,torch.optim.Adam(self.model.parameters(),lr=3e-4),data,generator,epochs=1)
        self.assertGreater(result['optimizer_steps'],0)
        self.assertFalse(torch.equal(before,self.model.intent_target.weight))
        for parameter in (self.model.intent_target.weight,self.model.intent_timescale.weight,self.model.travel_readout.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()),0.)

    def test_critic_precedes_current_intent_and_cannot_change_actor(self):
        n=self.model.p.units
        features=torch.randn(2,2,4*n+8)*.1;state=self.model.initial(2)
        torch.nn.init.constant_(self.model.critic[-1].weight,.2)
        _,a,_,_=self.model.dynamics(features,state,intent=torch.ones(2,1))
        _,b,_,_=self.model.dynamics(features,state,intent=-torch.ones(2,1))
        torch.testing.assert_close(a,b)
        (a-2.).square().sum().backward()
        for name,p in self.model.named_parameters():
            if not name.startswith('critic.'):self.assertIsNone(p.grad,name)

    def test_renewal_retains_sample_and_replays_event_probability(self):
        generator=torch.Generator().manual_seed(45)
        world=training_world(8,'cpu',generator,'fly',None)
        data,_=collect(self.model,world,64,generator,intent_exploration='renewal')
        previous=data['states'][3]
        held=data['refresh']==0
        torch.testing.assert_close(data['intent'][held],previous[held])
        self.assertTrue((data['refresh']==1).any())
        for t in (0,31,32,63):
            state=tuple(s[t] for s in data['states'])
            features,_=self.model.features(data['ego'][t],data['objects'][t])
            _,target,update=self.model.intention_distribution(features,state)
            event=data['refresh'][t];intent=data['intent'][t]
            expected=torch.where(event.bool(),update.log()+torch.distributions.Normal(target,self.model.intent_log_std.exp()).log_prob(intent),(1.-update).log()).sum(-1)
            mean,_,_,neural=self.model.dynamics(features,state,intent=intent,refresh=event)
            torch.testing.assert_close(neural['intent_log_prob'],expected)
            joint=expected+torch.distributions.Normal(mean,self.model.log_std.exp()).log_prob(data['latent'][t]).sum(-1)
            torch.testing.assert_close(joint,data['log_prob'][t])
        result=ppo_update(self.model,torch.optim.Adam(self.model.parameters(),lr=3e-4),data,generator,epochs=1)
        self.assertGreater(result['optimizer_steps'],0)
        self.assertGreater(float(self.model.intent_timescale.weight.grad.abs().sum()),0.)

    @torch.no_grad()
    def test_intent_persists_and_trainable_evidence_can_revise_it(self):
        n=self.model.p.units
        features=torch.zeros(1,2,4*n+8)
        state=self.model.initial(1);state[3].fill_(1.)
        for _ in range(5):_,_,state,_=self.model.dynamics(features,state)
        self.assertGreater(float(state[3]),.5)
        # Assign synthetic learned connections to exercise the available gate;
        # this is not evidence that training has learned these connections.
        self.model.intent_target.weight[:,2*n:3*n]=-4./n
        self.model.intent_timescale.weight[:,2*n:4*n]=-8./n
        blocked=features.clone();blocked[:,0,2*n:3*n]=1.
        _,_,clear_gate=self.model.intention_distribution(features,state)
        _,_,danger_gate=self.model.intention_distribution(blocked,state)
        self.assertGreater(float(danger_gate),float(clear_gate))
        for _ in range(3):_,_,state,_=self.model.dynamics(blocked,state)
        self.assertLess(float(state[3]),0.)

    def test_learning_worlds_keep_accessible_goals_and_distinct_tasks(self):
        generator=torch.Generator().manual_seed(43)
        world=training_world(64,'cpu',generator,'fly',None)
        self.assertEqual(world['subtask_names'],LEARNING_SUBTASKS)
        self.assertTrue((torch.bincount(world['subtask'])==8).all())
        self.assertGreater(float(clearance(world['pose'],moving_objects(world,0.),world['limits']).min()),.05)
        self.assertGreater(float(clearance(world['goal'],moving_objects(world,0.),world['limits']).min()),.05)
        self.assertTrue((world['actors'][world['subtask']==1,0,7]==1.).all())
        crossing=world['subtask']==7
        self.assertTrue((world['amplitude'][crossing,0]>.0).all())
        env=NavigationProxy(world,generator)
        middle=world['subtask']==6
        self.assertTrue(env.initially_past[middle,0].all())
        self.assertEqual(env.metrics()['subtasks']['turning_middle']['newly_passed_barriers_mean'],0.)

    @torch.no_grad()
    def test_checkpoint_keeps_intention_during_deterministic_execution(self):
        restored=model_from_checkpoint(dict(architecture=self.model.architecture,
            parameters=asdict(self.model.p),model=self.model.state_dict()))
        generator=torch.Generator().manual_seed(44)
        world=training_world(8,'cpu',generator,'fly',None)
        ego,objects=NavigationProxy(world,generator).observation(self.model.p)
        state=self.model.initial(8);state[3].fill_(.7)
        a,next_state,_=self.model.step(ego,objects,state)
        b,other,_=restored.step(ego,objects,state)
        torch.testing.assert_close(a,b)
        self.assertTrue((next_state[3]>0.).all())
        for x,y in zip(next_state,other):torch.testing.assert_close(x,y)

    def test_sampling_choices_cannot_consume_environment_or_motor_innovations(self):
        world=training_world(6,'cpu',torch.Generator().manual_seed(63),'single_fixed',None)
        traces=[]
        for intention,motor in ((False,False),(True,False),(False,True),(True,True)):
            data,_=collect(self.model,world,32,torch.Generator().manual_seed(64),diagnostics=True,
                streams=random_streams(65),intent_exploration='renewal',
                intent_stochastic=intention,motor_stochastic=motor)
            traces.append(data)
        for other in traces[1:]:
            for key in ('sensor_innovations','motor_innovations'):
                self.assertTrue(torch.equal(traces[0]['diagnostics'][key],other['diagnostics'][key]))
        # Matching random draws does not assert equal closed-loop observations.
        self.assertFalse(torch.equal(traces[0]['ego'],traces[-1]['ego']))
        for data in (traces[0],traces[1]):
            torch.testing.assert_close(data['latent'],data['diagnostics']['mean'])

    def test_fixed_curriculum_mirrors_and_rejoin_are_separate(self):
        world=training_world(12,'cpu',torch.Generator().manual_seed(66),'single_fixed',None)
        self.assertEqual(len(world['subtask_names']),6)
        self.assertGreater(float(clearance(world['pose'],moving_objects(world,0.),world['limits']).min()),.05)
        for positive,negative in ((4,6),(8,10)):
            reflection=world['pose'].new_tensor([1.,-1.,-1.])
            torch.testing.assert_close(world['pose'][positive]*reflection,world['pose'][negative])
            self.assertEqual(float(world['actors'][positive,0,1]),-float(world['actors'][negative,0,1]))
        env=NavigationProxy(world,torch.Generator().manual_seed(67))
        self.assertTrue(env.initially_past[world['subtask']>=4,0].all())
        self.assertFalse(env.initially_past[world['subtask']<4].any())

    def test_logged_drives_reconstruct_circuit_inputs(self):
        world=training_world(6,'cpu',torch.Generator().manual_seed(68),'single_fixed',None)
        ego,objects=NavigationProxy(world,torch.Generator().manual_seed(69)).observation(self.model.p)
        _,_,_,neural=self.model.policy(ego,objects,self.model.initial(6),intent=torch.full((6,1),.7))
        combined=neural['goal_projection']+neural['obstacle_projection']+neural['intent_projection']+neural['body_projection'][:,None]
        torch.testing.assert_close(combined[:,0],neural['fast_input'])
        torch.testing.assert_close(combined[:,1],neural['slow_input'])

    def test_intent_competition_changes_only_goal_contribution(self):
        model=FlyIntentCompetitionNetwork();model.load_state_dict(self.model.state_dict(),strict=False)
        n=model.p.units;features=torch.zeros(2,2,6*n+8)
        features[:,:,4*n:4*n+2]=.5;features[:,:,4*n+8:]=.3
        intent=torch.tensor([[0.],[.8]])
        base,_=self.model.project_intent(features,intent)
        driven,neural=model.project_intent(features,intent)
        torch.testing.assert_close(driven[0],base[0])
        torch.testing.assert_close(driven[:,:,2*n:],base[:,:,2*n:])
        self.assertLess(float(neural['intent_goal_retention'][1].detach()),1.)
        clear=features.clone();clear[:,:,4*n:4*n+2]=0.
        unchanged,_=model.project_intent(clear,intent)
        original,_=self.model.project_intent(clear,intent)
        torch.testing.assert_close(unchanged,original)
        driven[:,:,:2*n].sum().backward()
        self.assertGreater(float(model.raw_intent_competition.grad.abs()),0.)

    def test_competition_checkpoint_and_joint_replay(self):
        self.model=FlyIntentCompetitionNetwork()
        self.test_joint_replay_crosses_window_and_updates_intention()
        self.assertGreater(float(self.model.raw_intent_competition.grad.abs()),0.)
        self.test_checkpoint_keeps_intention_during_deterministic_execution()


if __name__=='__main__':unittest.main()
