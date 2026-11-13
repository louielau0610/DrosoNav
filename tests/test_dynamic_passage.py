"""Contracts behind the reviewed dynamic-entry and inertial-heading failures."""
import unittest
import numpy as np
from common.go2w.planar_gyro import yaw_rate
from common.go2w.dynamic_prediction import MotionTubeTracks
from common.go2w.dynamic_passage import PassageNavigator
from common.go2w.dynamic_navigation import DynamicCourse
from transient_persistent.bearing_rate_bias import BearingRateBias
from transient_persistent.registered_mapping import RegisteredHeading


class PassageTests(unittest.TestCase):
    def test_bearing_rate_separates_gyro_bias_from_actual_stationary_position_rotation(self):
        observer=BearingRateBias();estimator=RegisteredHeading();positions={}
        for step in range(251):
            positions[step]=(np.zeros(3),.01**2)
            packets=[dict(step=step,observations=[dict(identity='cue',bearing=.5-.03*step*.02)])] if step%2==0 else []
            observer.update(estimator,.036,packets,positions,step)
        self.assertGreater(observer.updates,0)
        self.assertAlmostEqual(estimator.x[1],.006,delta=.001)

    def test_tilted_body_rate_is_not_planar_heading_rate(self):
        roll,pitch=.5,-.3;roll_rate,pitch_rate,heading_rate=.1,-.4,.2
        body=np.array([roll_rate-heading_rate*np.sin(pitch),
            pitch_rate*np.cos(roll)+heading_rate*np.sin(roll)*np.cos(pitch),
            -pitch_rate*np.sin(roll)+heading_rate*np.cos(roll)*np.cos(pitch)])
        self.assertGreater(abs(body[2]-heading_rate),.1)
        self.assertAlmostEqual(yaw_rate(body,roll,pitch),heading_rate)

    def test_lost_axis_constrains_motion_without_erasing_existence(self):
        tracks=MotionTubeTracks(workspace_limits=[-1.,8.,-2.8,2.8]);history={}
        for step in range(0,101,5):
            history[step]=(np.zeros(3),.01**2)
            tracks.update([dict(step=step,detections=[dict(identity='actor',relative=np.array([3.,step*.01]),radius=.3)])],history)
        old=tracks.forecasts(100,[0.])[0]
        self.assertIn('segments',old)
        lost=tracks.forecasts(200,[0.,1.2])[0]
        self.assertEqual(lost['status'],'occluded')
        self.assertGreater(np.linalg.norm(lost['segments'][1,1]-lost['segments'][1,0]),
                           np.linalg.norm(lost['segments'][0,1]-lost['segments'][0,0]))
        self.assertLess(np.ptp(lost['segments'][:,:,0]),.02)
        self.assertLessEqual(abs(lost['segments'][:,:,1]).max(),2.8)

    def test_stationary_pause_keeps_axis_but_stops_acceleration_extrapolation(self):
        tracks=MotionTubeTracks();history={}
        for step in range(0,251,5):
            history[step]=(np.zeros(3),.01**2)
            tracks.update([dict(step=step,detections=[dict(identity='actor',relative=np.array([3.,min(2.,step*.02)]),radius=.3)])],history)
        prediction=tracks.forecasts(250,[0.,1.2,3.6])[0]
        self.assertTrue(prediction['stationary'])
        self.assertIn('axis',prediction)
        np.testing.assert_allclose(prediction['centers'],[[3.,2.]]*3,atol=.02)

    def test_observed_reversal_is_not_forgotten_at_the_window_edge(self):
        tracks=MotionTubeTracks();history={}
        for step in range(0,651,5):
            history[step]=(np.zeros(3),.01**2)
            tracks.update([dict(step=step,detections=[dict(identity='actor',relative=np.array([3.,1.5*np.cos(.5*step*.02)]),radius=.3)])],history)
        prediction=tracks.forecasts(650,[1.2])[0]
        self.assertEqual(prediction['model'],'oscillation_bank_axial')
        self.assertLess(abs(prediction['centers'][0,1]-1.5*np.cos(.5*14.2)),.2)

    def test_a_short_clear_stop_inside_crossing_is_not_a_continuation(self):
        nav=PassageNavigator(DynamicCourse({}));tracks=MotionTubeTracks()
        tracks.tracks['actor']=dict(x=np.array([3.,1.8,0.,0.,0.,0.]),p=np.eye(6)*.0001,step=100,radius=.3)
        tracks.models['actor']=dict(step=100,position=np.array([3.,1.8]),velocity=np.zeros(2),acceleration=np.zeros(2),
            covariance=np.ones((1,1))*.01,noise=np.ones(2)*.0001,degree=0,axis=np.array([0.,1.]),
            stationary=True,transverse_std=.01,oscillators=[],observed_min=np.array([3.,-1.8]),observed_max=np.array([3.,1.8]))
        tracks.calibration['actor']=[]
        nav.plan(np.array([3.,0.,0.]),np.zeros(2),.01**2,tracks,100)
        stop=next(r for r in nav.rejections if r['candidate']==nav.last['candidate_count']-1)
        self.assertIn('terminal_stopping_place',stop['reasons'])

    def test_second_actor_can_keep_occupying_or_move_independently(self):
        persistent=DynamicCourse(dict(dynamic=True,second_motion='persistent'))
        independent=DynamicCourse(dict(dynamic=True,second_motion='independent',second_phase=2.))
        self.assertEqual(persistent.centers(30.)[1,1],0.)
        self.assertNotAlmostEqual(independent.centers(13.)[1,1],independent.centers(17.)[1,1])

    def test_braking_exit_cannot_stop_inside_the_next_crossing(self):
        nav=PassageNavigator(DynamicCourse({}));tracks=MotionTubeTracks()
        for identity,x in (('first',3.),('second',4.5)):
            position=np.array([x,2.3])
            tracks.tracks[identity]=dict(x=np.r_[position,np.zeros(4)],p=np.eye(6)*.0001,step=100,radius=.3)
            tracks.models[identity]=dict(step=100,position=position,velocity=np.zeros(2),acceleration=np.zeros(2),
                covariance=np.ones((1,1))*.01,noise=np.ones(2)*.0001,degree=0,axis=np.array([0.,1.]),
                stationary=True,transverse_std=.01,oscillators=[])
            tracks.calibration[identity]=[]
        nav.plan(np.array([2.4,0.,0.]),np.array([.6,0.]),.01**2,tracks,100)
        self.assertTrue(any(p.get('reason')=='no_exterior_stop_between_crossings'
                            for p in nav.diagnostics['passages']))
        self.assertTrue(nav.certified)
        for gate in nav.gates(tracks,100):
            ahead,behind=nav.outside(nav.reserve_path[-1:],gate)
            self.assertTrue(ahead[0]>=0 or behind[0]<=0)

    def test_aligned_final_line_hands_off_before_the_old_distance_circle(self):
        nav=PassageNavigator(DynamicCourse({}));tracks=MotionTubeTracks()
        command=nav.command(np.array([7.4,.025,.03]),np.array([.20,0.]),.01**2,tracks,0)
        self.assertTrue(nav.terminal)
        self.assertEqual(nav.tracker.mode,'forward_arrival')
        self.assertGreater(command[0],0.)


if __name__=='__main__':unittest.main()
