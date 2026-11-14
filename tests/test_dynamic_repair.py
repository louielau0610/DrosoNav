"""Concrete docking and continuation regressions; synthetic rolling dynamics."""
import unittest
from types import SimpleNamespace
import numpy as np
from common.go2w.navigation import DT, TerminalPathTracker, wrap
from common.go2w.completion import ObservedCompletion
from common.go2w.dynamic_navigation import DynamicCourse
from common.go2w.dynamic_continuation import ContinuationNavigator
from common.go2w.dynamic_sensing import ObstacleTracks
from transient_persistent.motion_heading import MotionHeading
from transient_persistent.registered_mapping import RegisteredHeading


class DynamicRepairTests(unittest.TestCase):
    def test_slow_straight_approach_collects_the_same_required_displacement(self):
        estimator=RegisteredHeading();motion=MotionHeading()
        for step in range(101):
            xy=.20*step*DT*np.array([np.cos(.03),np.sin(.03)])
            motion.update(estimator,0.,xy,[.20,0.],step)
            if step<50:self.assertEqual(motion.accepted,0)
        self.assertGreaterEqual(motion.accepted,1)
        self.assertLess(abs(estimator.heading-.03),.03)

    def test_stationary_lateral_gap_is_corrected_until_observed_completion(self):
        for lateral in (-.047,.047):
            tracker=TerminalPathTracker();gate=ObservedCompletion()
            goal=np.zeros(3);pose=np.array([0.,lateral,0.]);velocity=np.zeros(2)
            tracker.goal=goal.copy();tracker.mode='hold'
            completed=False
            for _ in range(1500):
                command=tracker.command(pose,goal,np.zeros(2),velocity)
                velocity+=(1-np.exp(-DT/.28))*(command-velocity)
                f=np.array([np.cos(pose[2]),np.sin(pose[2])]);side=np.array([-f[1],f[0]])
                world_velocity=velocity[0]*f+.10*velocity[1]*side
                pose[:2]+=DT*world_velocity;pose[2]=wrap(pose[2]+DT*velocity[1])
                completed=gate.update(pose,world_velocity,velocity[1],.01**2,goal,True)
                if completed:break
            self.assertTrue(completed,(pose,tracker.last,gate.last))
            self.assertLess(np.linalg.norm(pose[:2]),gate.p.position_acceptance_m)

    def test_aligned_position_correction_does_not_request_reverse_reentry(self):
        tracker=TerminalPathTracker();goal=np.zeros(3);pose=np.array([-.15,0.,0.])
        modes=[]
        for _ in range(20):
            command=tracker.command(pose,goal,np.zeros(2),np.zeros(2))
            modes.append(tracker.mode)
        self.assertEqual(tracker.mode,'hold')
        self.assertGreater(command[0],0.)
        self.assertNotIn('reverse_approach',modes)

    def test_confidence_block_is_not_a_request_to_move(self):
        tracker=TerminalPathTracker();gate=ObservedCompletion();pose=np.zeros(3)
        for _ in range(80):
            command=tracker.command(pose,pose,np.zeros(2),np.zeros(2))
            self.assertFalse(gate.update(pose,[0.,0.],0.,.06**2,pose,True))
            np.testing.assert_array_equal(command,np.zeros(2))
        self.assertEqual(gate.last['completion_blocked'],8)
        self.assertTrue(gate.last['confirmation_only'])

    def navigator(self):
        course=DynamicCourse({})
        nav=ContinuationNavigator(SimpleNamespace(goal=course.goal,limits=course.limits,obstacles=course.obstacles))
        nav.p.reserve_clock='arrival';nav.p.recovery_curves=True;nav.p.recovery_origin=True
        return nav

    def test_stopping_sweep_has_a_finite_reachable_extent(self):
        nav=self.navigator()
        track=dict(x=np.array([3.,-1.,0.,.2,0.,0.]),step=0,radius=.3)
        safe=nav.legacy_stopping_place(np.array([[3.,2.,0.],[3.,-.8,0.]]),[(track,np.array([0.,1.]))])
        np.testing.assert_array_equal(safe,[True,False])

    def test_future_stop_checks_occupancy_after_arrival(self):
        nav=self.navigator();tracks=ObstacleTracks(jerk_std=0.)
        track=dict(x=np.array([0.,0.,0.,1.,0.,0.]),p=np.zeros((6,6)),step=0,radius=np.hypot(.23,.30))
        tracks.tracks['crossing']=track
        poses=np.array([[0.,2.3,0.]])
        self.assertTrue(nav.legacy_stopping_place(poses,[(track,np.array([0.,1.]))],0)[0])
        proof=nav.stopping_place(poses,tracks,0,arrival_s=1.2,hold_s=1.2)
        self.assertFalse(proof['safe'][0])
        self.assertAlmostEqual(proof['valid_until_s'],2.4)
        self.assertGreaterEqual(proof['first_conflict_time_s'][0],1.2)

    def test_reserve_uses_remaining_segment_and_absolute_end(self):
        nav=self.navigator();tracks=ObstacleTracks()
        nav.reserve_commands=np.zeros((10,2));nav.reserve_commands[:5,0]=-.25
        nav.reserve_step=100
        safe,clear,path,commands=nav.remaining_reserve(np.array([2.,0.,0.]),np.zeros(2),[],0.,[],105,tracks)
        self.assertTrue(safe)
        self.assertEqual(len(commands),10)  # .02 s left in segment zero, not ceil to segment one.
        expected=-.25*(1-np.exp(-.02/nav.p.response_s))*.02
        self.assertAlmostEqual(path[1,0]-path[0,0],expected)
        safe,_,_,_=nav.remaining_reserve(np.array([2.,0.,0.]),np.zeros(2),[],0.,[],160,tracks)
        self.assertFalse(safe)
        self.assertEqual(nav.reserve_rejection,'expired')

    def test_recovery_does_not_reward_retreat_for_omitting_its_start(self):
        nav=self.navigator();tracks=ObstacleTracks(jerk_std=0.)
        tracks.tracks['stationary']=dict(x=np.array([3.,0.,0.,0.,0.,0.]),p=np.eye(6),step=0,radius=.3)
        nav.crossing_axes(tracks,0);pose=np.array([1.,0.,0.]);twist=np.zeros(2)
        forecasts=nav.forecasts(tracks,0,np.arange(1,11)*.12)
        nav.p.recovery_origin=False
        old=nav.emergency(pose,twist,forecasts,0.,tracks,0)
        nav.p.recovery_origin=True
        fixed=nav.emergency(pose,twist,forecasts,0.,tracks,0)
        self.assertLess(old[0][0],0.)
        np.testing.assert_array_equal(fixed[0],np.zeros(2))
        self.assertFalse(fixed[3])  # Current positive clearance is not certification.

    def test_lost_motion_expires_but_object_occupancy_remains(self):
        tracks=ObstacleTracks()
        tracks.tracks['lost']=dict(x=np.array([0.,2.,0.,0.,1.,1.]),p=np.eye(6),step=0,radius=.3)
        lost=tracks.forecasts(200,[0.,1.2])[0]
        self.assertEqual(lost['status'],'occluded')
        np.testing.assert_array_equal(lost['centers'],[[0.,2.],[0.,2.]])
        self.assertGreater(lost['radius'][1],lost['radius'][0])
        frame=dict(step=200,detections=[dict(identity='lost',relative=np.array([0.,2.]),radius=.3)])
        tracks.update([frame],{200:(np.zeros(3),0.)})
        np.testing.assert_array_equal(tracks.tracks['lost']['x'][2:],np.zeros(4))
        self.assertLess(tracks.forecasts(200,[0.])[0]['radius'][0],.4)

    def test_wait_releases_and_has_a_checked_braking_continuation(self):
        nav=self.navigator();nav.speed=0.;nav.certified=True
        nav.plan(np.zeros(3),np.zeros(2),.01**2,ObstacleTracks(),0)
        self.assertGreater(nav.speed,0.)
        self.assertTrue(nav.last['backup_available'])
        self.assertGreaterEqual(nav.last['brake_clearance'],nav.p.margin_m)
        self.assertGreater(nav.reserve_path[-1,0],0.)

    def test_valid_goal_between_grid_cells_keeps_the_route_reachable(self):
        nav=ContinuationNavigator(DynamicCourse(dict(length=8.5)))
        field,origin,resolution=nav.route_field(ObstacleTracks(),0)
        ix,iy=np.rint(-origin/resolution).astype(int)
        self.assertTrue(np.isfinite(field[iy,ix]))
        nav.plan(np.zeros(3),np.zeros(2),.01**2,ObstacleTracks(),0)
        self.assertGreater(nav.last['feasible'],0)
        self.assertGreater(nav.speed,0.)

    def test_feasible_forward_handoff_preserves_motion(self):
        tracker=TerminalPathTracker();pose=np.array([-.28,.06,-.2])
        command=tracker.command(pose,np.zeros(3),np.zeros(2),np.array([.18,0.]))
        self.assertEqual(tracker.mode,'forward_arrival')
        self.assertGreater(command[0],0.)
        np.testing.assert_allclose(tracker.path[-1,:3],np.zeros(3),atol=1e-12)

    def test_reverse_waypoint_residual_continues_into_forward_correction(self):
        tracker=TerminalPathTracker();tracker.goal=np.zeros(3)
        tracker._plan_reverse(np.array([0.,.10,0.]))
        tracker.progress=len(tracker.path)-1
        pose=tracker.path[-1,:3]+np.array([.035,.07,0.])
        tracker.command(pose,tracker.goal,np.zeros(2),np.zeros(2))
        self.assertEqual(tracker.mode,'forward_arrival')

    def test_terminal_preview_is_current_and_rejects_a_blocked_maneuver(self):
        nav=self.navigator();tracks=ObstacleTracks();pose=np.array([7.85,0.,0.])
        command=nav.command(pose,np.zeros(2),.01**2,tracks,0)
        self.assertTrue(nav.terminal)
        np.testing.assert_array_equal(nav.path[0],pose)
        self.assertFalse(nav.steering.last['expression'])
        tracks.tracks['near_goal']=dict(x=np.array([8.2,0.,0.,0.,0.,0.]),
            p=np.eye(6)*.0001,step=0,radius=.3)
        result=nav.terminal_command(pose,np.zeros(2),.01**2,tracks,1)
        self.assertIsNone(result)
        self.assertFalse(nav.terminal)

    def test_handoff_cannot_strand_a_stopped_robot_outside_lateral_alignment(self):
        nav=self.navigator();pose=np.array([8.05,-.12,0.])
        self.assertFalse(nav.terminal_ready(pose,np.array([.3,0.])))
        self.assertTrue(nav.terminal_ready(pose,np.zeros(2)))
        self.assertIsNotNone(nav.terminal_command(pose,np.zeros(2),.01**2,ObstacleTracks(),0))


if __name__=='__main__':unittest.main()
