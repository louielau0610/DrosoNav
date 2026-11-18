"""Authority, causal input boundary and trainability of direct neural control."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from channel_competition.bio_navigation import BioNavigator, BioParameters, SplitNavigationNetwork, encode_observation
from channel_competition.bio_training import sample_world, rollout, clearance, surface_visibility, safety_risk, LOSS_WEIGHTS
from common.go2.dynamic_sensing import ObstacleTracks, surface_visible


class DirectNeuralTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(17)
        self.model=SplitNavigationNetwork()

    def test_long_rectangle_geometry_is_not_clipped_to_a_shorter_wall(self):
        objects=torch.zeros(1,4,11)
        objects[0,0]=torch.tensor([5.,2.95,0.,0.,np.hypot(6.,.15),0.,0.,1.,6.,.15,0.])
        pose=torch.zeros(1,3)
        _,encoded=encode_observation(pose,torch.zeros(1,2),torch.tensor([[10.,0.,0.]]),
            torch.tensor([[-1.,11.3,-2.8,2.8]]),objects,torch.zeros(1,2),torch.zeros(1),True,True,3)
        self.assertAlmostEqual(float(encoded[0,0,8]),6.,places=5)
        self.assertAlmostEqual(float(encoded[0,0,4]),np.hypot(6.,.15),places=5)

    def test_training_surface_visibility_matches_physical_detector(self):
        objects=[dict(center=[2.5,1.25],half_size=[.22,1.55]),
                 dict(center=[5.,2.95],half_size=[6.,.15]),
                 dict(center=[5.,-2.95],half_size=[6.,.15])]
        centers=np.array([o['center'] for o in objects])
        actors=torch.zeros(1,3,11)
        actors[0,:,:2]=torch.tensor(centers)
        actors[0,:,8:10]=torch.tensor([o['half_size'] for o in objects])
        actors[0,:,7]=1.
        for xy in ([0.,0.],[.734,1.968],[4.,-.8]):
            expected=[surface_visible(np.array(xy),j,centers,objects,5.) for j in range(3)]
            actual=surface_visibility(torch.tensor([[*xy,0.]]),actors)[0].tolist()
            self.assertEqual(actual,expected)

    def test_surface_coordinates_and_corner_order_preserve_geometry(self):
        model=SplitNavigationNetwork(BioParameters(circuit_version=5))
        # Exercise the learned residual rather than its initial zero output.
        torch.nn.init.normal_(model.surface_encoder[2].weight,std=.1)
        actors=torch.zeros(1,4,11)
        actors[0,0]=torch.tensor([5.,2.95,0.,0.,np.hypot(6.,.15),0.,0.,1.,6.,.15,0.])
        pose=torch.zeros(1,3)
        ego,objects=encode_observation(pose,torch.zeros(1,2),torch.tensor([[10.,0.,0.]]),
            torch.tensor([[-1.,11.3,-2.8,2.8]]),actors,torch.zeros(1,2),torch.zeros(1),True,True,5)
        expected=torch.tensor([[-1.,2.8],[-1.,3.1],[11.,2.8],[11.,3.1]])/4.
        torch.testing.assert_close(objects[0,0,12:].reshape(4,2),expected)
        shuffled=objects.clone()
        shuffled[:,:,12:]=objects[:,:,12:].reshape(1,4,4,2)[:,:,[3,0,2,1]].flatten(-2)
        state=model.initial(1)
        torch.testing.assert_close(model.step(ego,objects,state)[0],model.step(ego,shuffled,state)[0])

    def test_bounded_attention_still_learns_and_masks_missing_objects(self):
        model=SplitNavigationNetwork(BioParameters(circuit_version=5))
        ego=torch.randn(2,13)*100.
        objects=torch.randn(2,4,20);objects[:,:,7]=torch.tensor([1.,1.,0.,0.])
        command,_,neural=model.step(ego,objects,model.initial(2))
        self.assertTrue((neural['attention_query_norm']<=neural['attention_gain']*np.sqrt(24.)+1e-5).all())
        self.assertEqual(float(neural['object_attention'][:,:,2:4].detach().sum()),0.)
        command.sum().backward()
        self.assertGreater(float(model.attention_raw_gain.grad.abs().sum()),0.)
        self.assertGreater(float(model.object_query.weight.grad.abs().sum()),0.)

    def test_pair_training_reports_hard_subtasks_and_trains_surface_encoder(self):
        generator=torch.Generator().manual_seed(87121)
        world=sample_world(16,'cpu',generator,'turning_pair')
        self.assertEqual(torch.bincount(world['subtask'],minlength=4).tolist(),[4,0,6,6])
        selected=world['subtask']>=2
        self.assertGreater(float(clearance(world['pose'][selected],world['actors'][selected],world['limits'][selected]).min()),.05)
        self.assertEqual(int((world['actors'][selected,0,1]>0).sum()),6)
        model=SplitNavigationNetwork(BioParameters(circuit_version=5))
        loss,metrics=rollout(model,world,60,generator)
        loss.backward()
        for name in ('attention_raw_gain','surface_encoder.2.weight','object_query.weight','release.weight'):
            gradient=dict(model.named_parameters())[name].grad
            self.assertTrue(torch.isfinite(gradient).all(),name)
            self.assertGreater(float(gradient.abs().sum()),0.,name)
        self.assertEqual(sum(v['count'] for v in metrics['subtasks'].values()),16)
        weighted=sum(v['count']*v['proxy_arrival_fraction'] for v in metrics['subtasks'].values())/16
        self.assertAlmostEqual(weighted,metrics['proxy_arrival_fraction'])
        self.assertGreater(metrics['active_proxy_transitions'],0)
        self.assertLessEqual(metrics['active_proxy_transitions'],16*60)

    def test_equal_clearance_has_equal_object_and_boundary_training_cost(self):
        gap=torch.tensor(-.3,requires_grad=True)
        far=torch.full((7,),10.)
        objects=torch.cat((gap[None],far))[None]
        boundaries=torch.cat((far[:4],gap[None],far[4:]))[None]
        def cost(gaps):
            obstacle,boundary=safety_risk(gaps,4)
            return LOSS_WEIGHTS['collision']*obstacle+LOSS_WEIGHTS['boundary']*boundary+LOSS_WEIGHTS['peak_risk']*torch.maximum(obstacle,boundary)
        a,b=cost(objects),cost(boundaries)
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(torch.autograd.grad(a,gap,retain_graph=True)[0],torch.autograd.grad(b,gap)[0])

    def test_proxy_failure_cannot_collect_progress_through_a_wall(self):
        generator=torch.Generator().manual_seed(87112)
        world=sample_world(1,'cpu',generator,'motor')
        world['pose']=torch.zeros(1,3);world['goal']=torch.tensor([[3.,0.,0.]])
        world['limits']=torch.tensor([[-1.,4.3,-2.8,2.8]])
        world['actors'].zero_()
        world['actors'][0,0]=torch.tensor([1.2,0.,0.,0.,1.6,0.,0.,1.,.2,1.5,0.])
        world['amplitude'].zero_();world['lag'].fill_(.0001)
        world['gain'].fill_(1.);world['bias'].zero_()
        # Constant motor fixture only; it is never used by the simulator runner.
        probe=SimpleNamespace(p=self.model.p,initial=lambda batch,device:(),
            step=lambda ego,objects,state:(ego.new_tensor([[.75,0.]]),state,
                                            dict(motor_logits=ego.new_zeros(1,2))))
        _,metrics=rollout(probe,world,40,generator,noise=False)
        self.assertEqual(metrics['safety_failure_fraction'],1.)
        self.assertGreater(metrics['mean_final_distance_m'],2.)
        self.assertGreater(metrics['progress'],2.)
        self.assertEqual(metrics['proxy_arrival_fraction'],0.)
        self.assertEqual(metrics['false_observed_arrival_fraction'],0.)

    def test_gradient_windows_preserve_forward_recurrent_and_body_states(self):
        generator=torch.Generator().manual_seed(87113)
        world=sample_world(6,'cpu',generator,'avoid')
        full,_=rollout(self.model,world,80,generator,noise=False,gradient_window=0)
        truncated,_=rollout(self.model,world,80,generator,noise=False,gradient_window=16)
        torch.testing.assert_close(full,truncated)
        truncated.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters() if p.grad is not None))

    def test_turning_training_uses_clear_start_and_alternating_barriers(self):
        world=sample_world(32,'cpu',torch.Generator().manual_seed(87111),'turning')
        indices=slice(8,24)
        self.assertGreater(float(clearance(world['pose'][indices],world['actors'][indices],world['limits'][indices]).min()),.05)
        self.assertGreater(float(clearance(world['goal'][indices],world['actors'][indices],world['limits'][indices]).min()),.05)
        first=world['actors'][indices,0];second=world['actors'][indices,1]
        self.assertTrue((first[:,1]*second[:,1]<0).all())
        torch.testing.assert_close(first[:,1].abs()+first[:,9],torch.full((16,),2.8))
        self.assertEqual(int((first[:,1]>0).sum()),8)
        self.assertTrue((world['amplitude'][indices]==0).all())

    def test_both_populations_causally_reach_motors(self):
        ego=torch.randn(1,13);objects=torch.zeros(1,4,12)
        state=self.model.initial(1)
        for _ in range(20):_,state,_=self.model.step(ego,objects,state)
        original=self.model.step(ego,objects,state)[0]
        for start in (0,self.model.p.units):
            changed=[s.clone() for s in state]
            for s in changed[:3]:s[:,start:start+self.model.p.units]=0.
            result=self.model.step(ego,objects,tuple(changed))[0]
            self.assertGreater(float((original-result).detach().abs().max()),1e-5)

    def test_adapter_passes_neural_motors_through_between_updates(self):
        with TemporaryDirectory() as directory:
            checkpoint=Path(directory)/'model.pt'
            torch.save(dict(parameters=asdict(self.model.p),model=self.model.state_dict()),checkpoint)
            # Only information available to navigation is supplied, no schedule.
            course=SimpleNamespace(goal=np.array([8.,0.,0.]),limits=[-1.,9.3,-2.8,2.8])
            nav=BioNavigator(course,checkpoint)
            tracks=ObstacleTracks()
            for step in range(20):
                command=nav.command(np.array([1.,0.,0.]),np.zeros(2),.001,tracks,step)
                np.testing.assert_array_equal(command,nav.state[-1][0].detach().numpy())
            self.assertEqual(nav.updates,4)
            self.assertEqual(nav.budget()['public_planner_calls'],0)

    def test_proxy_loss_trains_sensing_recurrence_gate_and_motor_readout(self):
        generator=torch.Generator().manual_seed(11)
        world=sample_world(6,'cpu',generator,'avoid')
        # Include the slow P->H synapse filling before checking gate gradients.
        loss,_=rollout(self.model,world,40,generator)
        loss.backward()
        for name in ('object_encoder.0.weight','object_query.weight','encoder.0.weight','release.weight','raw','decoder.2.weight'):
            parameter=dict(self.model.named_parameters())[name]
            self.assertIsNotNone(parameter.grad,name)
            self.assertTrue(torch.isfinite(parameter.grad).all(),name)
            self.assertGreater(float(parameter.grad.abs().sum()),0.,name)
        self.assertGreater(float(self.model.object_encoder[0].weight.grad[:,8:].abs().sum()),0.)

    @torch.no_grad()
    def test_split_recurrence_holds_cue_and_inhibition_releases_it(self):
        self.model=SplitNavigationNetwork(BioParameters(circuit_version=1))
        n=self.model.p.units
        # Controlled cue isolates the circuit motif from the learned encoder.
        for parameter in self.model.encoder.parameters():parameter.zero_()
        self.model.release.weight.zero_()
        self.model.encoder[-1].bias[n:]=-8.
        self.model.encoder[-1].bias[2:6]=1.
        ego=torch.zeros(1,13);objects=torch.zeros(1,4,8)
        state=self.model.initial(1)
        for _ in range(30):_,state,_=self.model.step(ego,objects,state)
        self.model.encoder[-1].bias[:n]=0.
        cut=tuple(value.clone() for value in state)
        for _ in range(100):
            _,state,_=self.model.step(ego,objects,state)
            _,cut,_=self.model.step(ego,objects,cut,intervention='no_recurrence')
        self.assertGreater(float(state[0][0,:n].max()),.8)
        self.assertGreater(float(state[0][0,n:2*n].max()),.8)
        self.assertLess(float(cut[0][0,:2*n].max()),.01)
        self.model.encoder[-1].bias[n:]=8.
        for _ in range(100):_,state,_=self.model.step(ego,objects,state)
        self.assertLess(float(state[0][0,:2*n].max()),.01)

    def test_object_order_and_padding_do_not_change_decision(self):
        ego=torch.randn(2,13);objects=torch.randn(2,4,12)
        objects[:,:,7]=torch.tensor([1.,1.,1.,0.])
        state=self.model.initial(2)
        command,state,_=self.model.step(ego,objects,state)
        reference=self.model.step(ego,objects,state)[0]
        shuffled=objects[:,[2,0,3,1]].clone()
        shuffled[:,2,:7]=99.
        result=self.model.step(ego,shuffled,state)[0]
        torch.testing.assert_close(result,reference)

    def test_new_object_can_rewrite_existing_population_state(self):
        ego=torch.randn(1,13);objects=torch.zeros(1,4,12)
        objects[0,0,:8]=torch.tensor([.5,.1,0.,0.,.35,.1,.03,1.])
        state=self.model.initial(1)
        for _ in range(25):_,state,_=self.model.step(ego,objects,state)
        changed=objects.clone();changed[0,1,:8]=torch.tensor([.25,-.15,0.,.3,.4,.1,.03,1.])
        a=state;b=tuple(t.clone() for t in state)
        for _ in range(10):
            original,a,_=self.model.step(ego,objects,a)
            updated,b,z=self.model.step(ego,changed,b)
        self.assertGreater(float((updated-original).detach().abs().max()),1e-5)
        self.assertTrue((z['object_attention'][:,:,1]>0).all())

    def test_proxy_arrival_no_longer_requires_zero_lateral_translation(self):
        generator=torch.Generator().manual_seed(9)
        world=sample_world(1,'cpu',generator,'motor')
        world['success_mode']='goal_marker_overlap'
        world['pose']=torch.zeros(1,3);world['goal']=torch.zeros(1,3)
        world['limits']=torch.tensor([[-2.,2.,-2.,2.]])
        world['body_response']=torch.zeros(1,3,8)
        world['body_response'][0,2,-1]=.1
        _,moving=rollout(self.model,world,1,generator,noise=False)
        world['body_response'][0,2,-1]=0.
        _,stopped=rollout(self.model,world,1,generator,noise=False)
        self.assertEqual(moving['proxy_arrival_fraction'],1.)
        self.assertEqual(stopped['proxy_arrival_fraction'],1.)

    def test_thin_wall_does_not_fill_free_goal_with_its_bounding_circle(self):
        pose=torch.zeros(1,3);actors=torch.zeros(1,4,11)
        actors[0,0]=torch.tensor([.81,0.,0.,0.,np.hypot(.06,.9),0.,0.,1.,.06,.9,0.])
        limits=torch.tensor([[-2.,2.,-2.,2.]])
        rectangle_gap=clearance(pose,actors,limits)[0,0]
        circle_gap=clearance(pose,actors[:,:,:8],limits)[0,0]
        self.assertAlmostEqual(float(rectangle_gap),.28,places=5)
        self.assertLess(float(circle_gap),0.)
        _,objects=encode_observation(pose,torch.zeros(1,2),pose,limits,actors,
            torch.zeros(1,2),torch.zeros(1),True,True,4)
        self.assertAlmostEqual(float(objects[0,0,4]),.06,places=5)


if __name__=='__main__':unittest.main()
