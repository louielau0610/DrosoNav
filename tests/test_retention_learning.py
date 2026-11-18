from dataclasses import asdict
import unittest

import torch
from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.fly_navigation import (FlyBoundedPopulationNetwork, FlyFrontalMotionNetwork,
    FlyMotionConsolidationNetwork, FlyProgressRevisionNetwork)
from channel_competition.intent_feedback import inherit
from channel_competition.physical_learning import training_optimizer
from channel_competition.retention_learning import shared_student, student_from_parent


class RetentionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1132)
        self.parent=FlyBoundedPopulationNetwork()
        self.model=student_from_parent(self.parent)
        self.ego=torch.zeros(2,13)
        self.ego[:,0]=1.2
        self.ego[:,3]=1.
        self.objects=torch.zeros(2,8,12)

    def test_zero_update_inherits_commands_and_samples_and_loads(self):
        parent,model=self.parent,self.model
        states=[m.initial(2) for m in (parent,model)]
        generators=[torch.Generator().manual_seed(333) for _ in states]
        for _ in range(3):
            outputs=[m.step(self.ego,self.objects,s,generator=g)
                     for m,s,g in zip((parent,model),states,generators)]
            torch.testing.assert_close(outputs[0][0],outputs[1][0])
            for key in ("intent_target","intent_update","intent","intent_refresh"):
                torch.testing.assert_close(outputs[0][2][key],outputs[1][2][key])
            states=[o[1] for o in outputs]
        loaded=model_from_checkpoint(dict(architecture=model.architecture,parameters=asdict(model.p),model=model.state_dict()))
        self.assertEqual(loaded.budget()["dynamic_scalars"],parent.budget()["dynamic_scalars"]+2)
        self.assertEqual(loaded.budget()["deployment_parameters"],parent.budget()["deployment_parameters"]+47)

    def test_progress_precedes_choice_and_saturated_correction_has_gradient(self):
        model=self.model
        state=model.initial(2)
        with torch.no_grad():
            model.intent_target.bias.fill_(12.)
            model.intent_target.weight.zero_()
        _,_,first,_=model.policy(self.ego,self.objects,state,intent=torch.zeros(2,1))
        torch.testing.assert_close(first[4][:,1],torch.zeros(2))
        self.ego[:,0]-=.1
        f,_=model.features(self.ego,self.objects)
        opts=[model.dynamics(f,first,intent=torch.full((2,1),i)) for i in (-1.,1.)]
        torch.testing.assert_close(opts[0][3]["passage_progress"],opts[1][3]["passage_progress"])
        self.assertTrue((opts[0][3]["passage_progress"][:,1]>0.).all())
        torch.testing.assert_close(opts[0][3]["intent_target"],opts[1][3]["intent_target"])
        training_optimizer(model,scope="passage")
        (opts[0][3]["intent_target"].sum()+opts[0][0].sum()).backward()
        self.assertGreater(model.proposal_feedback.weight.grad.abs().sum().item(),0.)
        self.assertGreater(model.premotor_feedback.weight.grad.abs().sum().item(),0.)
        self.assertTrue(all(not p.requires_grad for name,p in model.named_parameters()
            if not name.startswith(("proposal_feedback.","premotor_feedback.","critic."))))

    def test_track_motion_and_preceding_choice_modulate_only_the_learned_feedback(self):
        model=FlyMotionConsolidationNetwork(self.parent.p)
        weights=model.state_dict()
        weights.update(self.model.state_dict())
        model.load_state_dict(weights)
        with torch.no_grad():
            model.motion_range.copy_(torch.tensor([.12,.35]))
            model.revision_gain.fill_(1.)
            model.intent_revision.bias.fill_(1.)
            model.premotor_feedback.weight.fill_(.4)
        objects=self.objects.clone()
        objects[:,0,2]=1.
        objects[1,0,7]=1.
        state=model.initial(2)
        expected=self.model.policy(self.ego,objects,self.model.initial(2))
        current=model.policy(self.ego,objects,state,intent=torch.ones(2,1))
        torch.testing.assert_close(current[3]["intent_target"],expected[3]["intent_target"])
        torch.testing.assert_close(current[3]["intent_update"],expected[3]["intent_update"])
        features,_=model.features(self.ego,objects)
        self.assertEqual(model.value_context(features,state).shape[-1],model.critic[0].in_features)
        for _ in range(5):
            current=model.policy(self.ego,objects,current[2],intent=torch.ones(2,1))
        activity=current[3]["motion_feedback_gain"][:,0]
        torch.testing.assert_close(activity,torch.tensor([0.,1.]))
        self.assertEqual(current[3]["premotor_correction"][0].abs().sum().item(),0.)
        self.assertGreater(current[3]["premotor_correction"][1].abs().sum().item(),0.)
        self.assertEqual(len(current[2]),len(model.recurrent_state_names))

    def test_shared_actor_transfer_recovers_the_two_static_parent_endpoints(self):
        old=FlyFrontalMotionNetwork(self.parent.p)
        base=inherit(self.parent)
        revised=inherit(self.parent)
        with torch.no_grad():
            revised.intent_target.weight.add_(.08)
            revised.intent_timescale.bias.sub_(.12)
            revised.critic[0].bias.add_(.5)
        teachers=dict(v15=old,v21=self.parent,v22=revised)
        for gain,expected in ((0.,base),(1.,revised)):
            result=shared_student(teachers,1.,gain)
            for name,p in result.named_parameters():
                target=base if name.startswith("critic.") else expected
                torch.testing.assert_close(p,target.get_parameter(name))

    def test_low_progress_feedback_uses_prechoice_state_and_preserves_zero_strength_actor(self):
        base=inherit(self.parent)
        model=FlyProgressRevisionNetwork(base.p)
        weights=model.state_dict()
        weights.update(base.state_dict())
        model.load_state_dict(weights)
        state=model.initial(2)
        state[3].fill_(1.)
        state[4][:,2]=1.
        expected=base.policy(self.ego,self.objects,state[:4],intent=state[3])
        old=model.policy(self.ego,self.objects,state,intent=state[3])
        torch.testing.assert_close(old[0],expected[0])
        torch.testing.assert_close(old[3]["intent_target"],expected[3]["intent_target"])
        with torch.no_grad():model.revision_strength.fill_(-1.)
        first=model.policy(self.ego,self.objects,state,intent=state[3])
        opposite=model.policy(self.ego,self.objects,state,intent=-state[3])
        self.assertTrue((first[3]["intent_target"]<old[3]["intent_target"]).all())
        torch.testing.assert_close(first[3]["intent_update"],old[3]["intent_update"])
        torch.testing.assert_close(first[3]["intent_target"],opposite[3]["intent_target"])
        torch.testing.assert_close(first[3]["revision_memory"],opposite[3]["revision_memory"])


if __name__=="__main__":
    unittest.main()
