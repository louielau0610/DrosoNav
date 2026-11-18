from dataclasses import asdict
import unittest

import torch

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.fly_navigation import FlyBoundedPopulationNetwork
from channel_competition.restart_learning import choose, restart_case
from channel_competition.restart_network import FlyApproachResponseNetwork, FlyMotionOnsetNetwork, FlySelectiveOnsetNetwork
from tests.test_motion_anticipation import observation


class RestartLearningTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(116)
        torch.set_num_threads(1)
        self.parent=FlyBoundedPopulationNetwork()
        self.student=FlyApproachResponseNetwork(self.parent.p)
        state=self.student.state_dict()
        state.update(self.parent.state_dict())
        self.student.load_state_dict(state)

    @torch.no_grad()
    def test_static_renewals_and_actions_match_after_learning_and_reload(self):
        self.student.motion_brake_change.fill_(-1.)
        new=model_from_checkpoint(dict(architecture=self.student.architecture,
            parameters=asdict(self.student.p),model=self.student.state_dict()))
        models=(self.parent,new)
        ego,objects=observation((1.2,.6),(0.,0.))
        states=[m.initial(1) for m in models]
        generators=[torch.Generator().manual_seed(121) for _ in models]
        for _ in range(8):
            result=[m.step(ego,objects,s,generator=g) for m,s,g in zip(models,states,generators)]
            for old,trained in zip(result[0][1],result[1][1]):
                torch.testing.assert_close(old,trained,atol=0.,rtol=0.)
            torch.testing.assert_close(result[0][0],result[1][0],atol=0.,rtol=0.)
            states=[r[1] for r in result]
        self.assertEqual(float(result[1][2]["approach_activity"]),0.)

    @torch.no_grad()
    def test_modulation_changes_motion_inhibition_without_changing_choice_or_turn(self):
        ego,objects=observation((1.1,.6),(-.65,-.5))
        choice=torch.tensor([[.4]])
        state=self.student.initial(1)
        state[-1].fill_(.8)
        parent=self.parent.policy(ego,objects,state[:4],intent=choice)
        baseline=self.student.policy(ego,objects,state,intent=choice)
        self.student.motion_brake_change.fill_(-1.)
        learned=self.student.policy(ego,objects,state,intent=choice)
        self.assertGreater(float(learned[3]["approach_activity"]),0.)
        torch.testing.assert_close(baseline[3]["motor_base_inhibition"],parent[3]["motor_base_inhibition"])
        torch.testing.assert_close(learned[0],parent[0])
        torch.testing.assert_close(learned[1],parent[1])
        for key in ("intent_target","intent_update","turn_intent","fast","sustained"):
            torch.testing.assert_close(learned[3][key],parent[3][key])
        self.assertLess(float(learned[3]["motion_inhibition_change"].min()),0.)
        self.assertTrue((learned[3]["motor_base_inhibition"]>=0.).all())
        action=self.student.motor_command(learned[0],learned[3])
        self.assertTrue(torch.isfinite(self.student.motor_log_prob(learned[0],learned[3],learned[3]["motor_logits"])).all())
        torch.testing.assert_close(action[:,1],self.parent.motor_command(parent[0],parent[3])[:,1])

    def test_course_and_selection_preserve_parent_successes(self):
        source={"seed":42,"spec":{"name":"left","objects":[{"name":"restart_3","motion":{"times":[0.,27.,30.,35.]}}]}}
        shifted=restart_case(source,24.,51)
        self.assertEqual(shifted["spec"]["objects"][0]["motion"]["times"],[0.,24.,27.,32.])
        self.assertEqual(source["spec"]["objects"][0]["motion"]["times"][1],27.)
        def result(states):
            return [dict(task=str(i),safe=s,time_s=26.,collision=not s) for i,s in enumerate(states)]
        parent=result([1,0,0,1,1])
        rows=dict(v21=parent,tie=parent,loss=result([0,1,1,1,1]))
        gains=dict(v21=0.,tie=-.5,loss=-1.,win=.75)
        self.assertEqual(choose(rows,gains)[0],"v21")
        rows["win"]=result([1,1,0,1,1])
        self.assertEqual(choose(rows,gains)[0],"win")

    @torch.no_grad()
    def test_onset_and_ongoing_motion_produce_different_braking_at_the_same_observation(self):
        new=FlyMotionOnsetNetwork(self.parent.p)
        weights=new.state_dict()
        weights.update(self.student.state_dict())
        new.load_state_dict(weights)
        new.motion_brake_change.fill_(-1.)
        new.contrast_range.copy_(torch.tensor([.15,.4]))
        ego,objects=observation((1.1,.6),(-.65,-.5))
        features,neural=new.features(ego,objects)
        state=new.initial(1)
        state[4].fill_(.8)
        current=neural["motion_reliability"].amax(-1,keepdim=True)
        quiet=(*state[:5],torch.zeros_like(current))
        ongoing=(*state[:5],current)
        choice=torch.tensor([[.3]])
        new_motion=new.dynamics(features,quiet,intent=choice)
        steady=new.dynamics(features,ongoing,intent=choice)
        base=self.parent.policy(ego,objects,state[:4],intent=choice)
        self.assertEqual(float(steady[3]["motion_response_activity"]),0.)
        self.assertGreater(float(new_motion[3]["motion_response_activity"]),0.)
        torch.testing.assert_close(steady[3]["motor_base_inhibition"],base[3]["motor_base_inhibition"],atol=0.,rtol=0.)
        self.assertLess(float(new_motion[3]["motion_inhibition_change"].min()),0.)
        self.assertEqual(len(new_motion[2]),len(new.recurrent_state_names))

    def test_recruitment_is_silent_below_the_fitted_range_after_reload(self):
        model=FlySelectiveOnsetNetwork(self.parent.p)
        model.recruitment_range.copy_(torch.tensor([.6,1.]))
        loaded=model_from_checkpoint(dict(architecture=model.architecture,
            parameters=asdict(model.p),model=model.state_dict()))
        levels=torch.tensor([0.,.59,.6,.8,1.])
        torch.testing.assert_close(loaded.recruited_response(levels),torch.tensor([0.,0.,0.,.5,1.]))
        self.assertEqual(loaded.recurrent_state_names,FlyMotionOnsetNetwork.recurrent_state_names)


if __name__=="__main__":
    unittest.main()
