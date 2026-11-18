import unittest

import numpy as np
import torch

from channel_competition.bio_navigation import model_from_checkpoint
from channel_competition.object_motion import (
    FlyCommandPaceNetwork, FlyCrossingPaceNetwork, FlyObjectMotionNetwork, FlyObjectTurnNetwork, FlyOpponentPassageNetwork,
    object_history, retained_crossing_need)
from channel_competition.restart_replay import MODELS
from common.go2.detection_association import DetectionAssociation
from common.go2.dynamic_sensing import ObstacleTracks


class ObjectMotionTests(unittest.TestCase):
    def test_outward_bearing_in_body_margin_sees_the_next_wall(self):
        from channel_competition.fly_navigation import body_directional_field
        from tests.test_motion_anticipation import observation
        ego, boxes = observation((0., .5), (0., 0.))
        _, other = observation((0., -2.), (0., 0.))
        boxes[:, 1] = other[:, 0]
        extent = torch.tensor([.44, .30])
        rays = torch.tensor([[0., 1.], [0., -1.]])
        before = body_directional_field(ego, boxes, rays, extent)
        after = body_directional_field(ego, boxes, rays, extent, preserve_contact_direction=True)
        torch.testing.assert_close(before[0, 0], torch.zeros(2))
        torch.testing.assert_close(after[0, 0]*5., torch.tensor([0., 2.-.28-.30]))
        reliable = body_directional_field(ego, boxes, rays, extent, preserve_contact_direction=True, use_margin_uncertainty=True)
        torch.testing.assert_close(reliable, after)
        boxes[0, 0, 1] = .575/4.
        shallow = body_directional_field(ego, boxes, rays, extent, preserve_contact_direction=True, use_margin_uncertainty=True)
        torch.testing.assert_close(shallow[0, 0], torch.zeros(2))

    def test_passage_geometry_reflects_and_an_inactive_synapse_preserves_the_parent(self):
        from tests.test_motion_anticipation import observation
        parent = model_from_checkpoint(torch.load(
            "channel_competition/models/crossing_pace_persistent_01/persistent_support.pt", weights_only=True))
        model = FlyOpponentPassageNetwork(parent.p)
        model.load_state_dict({**model.state_dict(), **parent.state_dict()})
        ego, boxes = observation((.35, 1.1), (-.2, -.65))
        _, mirror = observation((.35, -1.1), (-.2, .65))
        geometry = model.passage_geometry(boxes)
        reflected = model.passage_geometry(mirror)
        torch.testing.assert_close(geometry[..., :-1], reflected[..., :-1])
        torch.testing.assert_close(geometry[..., -1], -reflected[..., -1])
        keyed = torch.cat((boxes, boxes[..., 7:8]), -1)
        state = model.initial(1)
        state[4][0, 0], state[5][0, 0] = 1., 1.
        args = dict(intent=torch.zeros(1, 1), with_value=False)
        with torch.no_grad():
            old, _, _, before = parent.policy(ego, keyed, state, **args)
            new, _, _, after = model.policy(ego, keyed, state, **args)
            self.assertGreater(float(after["passage_activity"][0, 0]), 0.)
            self.assertEqual(float(after["passage_activity"][0, 1:].sum()), 0.)
            torch.testing.assert_close(parent.motor_command(old, before), model.motor_command(new, after), rtol=0., atol=0.)
            model.passage_opponent_gain.fill_(2.)
        native = torch.tensor([-2., 1., -2.])
        drive = model.passage_travel(native, torch.tensor([1., 1., 0.]))
        torch.testing.assert_close(drive, torch.tensor([2., 1., -2.]))
        drive.sum().backward()
        self.assertEqual(float(model.passage_opponent_gain.grad), 2.)

    @torch.no_grad()
    def test_crossing_pace_is_mirror_symmetric_and_preserves_other_motor_channels(self):
        from tests.test_motion_anticipation import observation
        parent = model_from_checkpoint(torch.load("channel_competition/models/object_motion_01/v29.pt",
                                                  map_location="cpu",weights_only=True))
        model = FlyCrossingPaceNetwork(parent.p)
        model.load_state_dict({**model.state_dict(),**parent.state_dict()})
        ego,boxes = observation((.5,1.4),(0.,-.7))
        _,mirror = observation((.5,-1.4),(0.,.7))
        _,receding = observation((.5,1.4),(0.,.7))
        cue = model.crossing_evidence(boxes)
        torch.testing.assert_close(cue,model.crossing_evidence(mirror))
        self.assertGreater(float(cue[0,0]),0.)
        self.assertEqual(float(model.crossing_evidence(receding).max()),0.)
        keys = torch.zeros_like(boxes[:,:,:1])
        keys[0,0,0] = 8.
        keyed = torch.cat((boxes,keys),-1)
        state = model.initial(1)
        state[4][0,0] = 8.
        state[6][0,0] = 0.
        intent = torch.tensor([[.3]])
        original,_,_,old = parent.policy(ego,keyed,state,intent=intent)
        off,_,_,neutral = model.policy(ego,keyed,state,intent=intent)
        torch.testing.assert_close(off,original,rtol=0.,atol=0.)
        torch.testing.assert_close(neutral["motor_base_inhibition"],old["motor_base_inhibition"],rtol=0.,atol=0.)
        model.crossing_scale.copy_(cue[0,0])
        model.pace_gain.fill_(2.)
        on,_,_,active = model.policy(ego,keyed,state,intent=intent)
        self.assertGreater(float(active["crossing_forward_support"]),0.)
        self.assertLess(float(active["motor_base_inhibition"][0,0]),float(old["motor_base_inhibition"][0,0]))
        torch.testing.assert_close(on[:,1],original[:,1],rtol=0.,atol=0.)
        torch.testing.assert_close(active["motor_base_inhibition"][:,1],old["motor_base_inhibition"][:,1],rtol=0.,atol=0.)
        conditioned = FlyCommandPaceNetwork(parent.p)
        conditioned.load_state_dict(model.state_dict())
        _,_,_,comparison = conditioned.policy(ego,keyed,state,intent=intent)
        expected_speed = parent.motor_command(original,dict(old))[:,0]
        torch.testing.assert_close(comparison["pace_native_forward"],expected_speed,rtol=0.,atol=0.)
        _,t,edge = conditioned.crossing_geometry(keyed)
        torch.testing.assert_close(comparison["crossing_shortfall_m"],edge-expected_speed[:,None]*t)
        _,behind = observation((-.8,1.4),(0.,-.7))
        _,_,_,clear = conditioned.policy(ego,torch.cat((behind,keys),-1),state,intent=intent)
        self.assertLess(float(clear["crossing_shortfall_m"][0,0]),0.)
        self.assertEqual(float(clear["crossing_recruitment"][0,0]),0.)

    def test_crossing_need_follows_the_active_track_and_releases_at_silence(self):
        result = retained_crossing_need(torch.tensor([[9.,7.,12.]]),torch.tensor([[7.,9.,11.]]),
            torch.tensor([[.3,1.,.8]]),torch.tensor([[.2,.4,.1]]),torch.tensor([[.8,0.,.6]]))
        torch.testing.assert_close(result,torch.tensor([[1.,0.,.1]]))

    @torch.no_grad()
    def test_persistent_policy_records_each_recurrent_component_for_training(self):
        from tests.test_motion_anticipation import observation
        checkpoint = "channel_competition/models/crossing_pace_persistent_01/persistent_support.pt"
        model = model_from_checkpoint(torch.load(checkpoint,map_location="cpu",weights_only=True))
        ego,boxes = observation((.5,1.4),(0.,-.7))
        keys = torch.zeros_like(boxes[:,:,:1])
        keys[0,0,0] = 8.
        _,_,updated,record = model.policy(ego,torch.cat((boxes,keys),-1),model.initial(1),intent=torch.tensor([[.3]]))
        for name,actual in zip(model.recurrent_state_names,updated,strict=True):
            torch.testing.assert_close(record[name],actual)

    def test_sample_pose_and_geometry_associate_reordered_boxes(self):
        association = DetectionAssociation()
        tracks = ObstacleTracks()
        def box(x, name):
            return dict(relative=np.array([x,0.]),radius=.3,half_size=[.2,.2],relative_yaw=0.,identity=name)
        def frame(stamp,boxes,pose_x):
            history = {stamp:(np.array([pose_x,0.,0.]),0.)}
            return [(b["identity"],b["axis_identity"]) for b in
                    association.update([dict(step=stamp,detections=boxes)],tracks,history)[0]["detections"]]
        first = frame(0,[box(1.,"a"),box(3.,"b")],0.)
        self.assertEqual(frame(5,[box(1.5,"a"),box(-.5,"b")],1.5),first[::-1])
        new_track,old_axis = frame(75,[box(-.5,"a")],1.5)[0]
        self.assertNotIn(new_track,[key for key,_ in first])
        self.assertEqual(old_axis,first[0][1])

    def test_memory_follows_track_and_a_new_track_gets_a_fresh_background(self):
        old = (torch.tensor([[7.,9.,0.]]),torch.tensor([[.4,.3,0.]]),torch.tensor([[.2,.85,0.]]))
        keys = torch.tensor([[9.,7.,10.]])
        moving = torch.full_like(keys,.9)
        drive = torch.full((1,3,2),.3)
        _,contrast,response = object_history(keys,moving,drive,old,.1,.1,torch.tensor([.2,.5]))
        torch.testing.assert_close(contrast,torch.tensor([[.05,.7,-.1]]))
        torch.testing.assert_close(response,torch.tensor([[0.,1.,0.]]))

    @torch.no_grad()
    def test_only_recruited_source_changes_before_saturation(self):
        parent = model_from_checkpoint(torch.load(MODELS["v21"],map_location="cpu",weights_only=True))
        model = FlyObjectMotionNetwork(parent.p)
        state_dict = model.state_dict()
        state_dict.update(parent.state_dict())
        model.load_state_dict(state_dict)
        model.contrast_range.copy_(torch.tensor([.15,.38]))
        model.motion_brake_change.fill_(-1.)
        from tests.test_motion_anticipation import observation
        ego,objects = observation((.8,.4),(-.7,-.4))
        objects[:,1] = objects[:,0]
        objects[:,1,1] *= -1
        keys = objects.new_zeros((1,objects.shape[1],1))
        keys[0,:2,0] = torch.tensor([8.,12.])
        keyed = torch.cat((objects,keys),-1)
        state = model.initial(1)
        state[4][0,:2] = keys[0,:2,0]
        state[5][:,:2] = .8
        state[6][0,0] = 0.
        baseline = parent.policy(ego,objects,state[:4],intent=torch.tensor([[.3]]))
        result = model.policy(ego,keyed,state,intent=torch.tensor([[.3]]))
        neural = result[3]
        torch.testing.assert_close(neural["object_response"][0,:2],torch.tensor([1.,0.]))
        first,second = neural["object_brake_sources"][0,:2]
        self.assertGreater(float(second.sum()),0.)
        gain = torch.nn.functional.softplus(model.anticipation.raw_brake_gain)*torch.nn.functional.softplus(model.raw_brake)
        expected = (torch.exp(-(first+second))-torch.exp(-second))*gain
        torch.testing.assert_close(neural["motion_inhibition_change"][0],expected)
        torch.testing.assert_close(result[0],baseline[0],rtol=0.,atol=0.)

        coupled = FlyObjectTurnNetwork(parent.p)
        weights = coupled.state_dict()
        weights.update(model.state_dict())
        coupled.load_state_dict(weights)
        coupled.onset_turn_gain.fill_(1.)
        turned, _, _, fields = coupled.policy(ego,keyed,state,intent=torch.tensor([[.3]]))
        lateral = keyed[0,0,1] / keyed[0,0,:2].norm()
        torch.testing.assert_close(fields["onset_turn_change"][0],-lateral.tanh())
        torch.testing.assert_close(turned[:,0],result[0][:,0],rtol=0.,atol=0.)
        self.assertLess(float(turned[0,1]),float(result[0][0,1]))


if __name__=="__main__":
    unittest.main()
