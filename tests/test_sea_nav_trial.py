"""Integration checks use the author's locally downloaded, unmodified ONNX."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from channel_competition.sea_nav_trial import (DEFAULT_OUTPUT, RaySensor, SeaNavPolicy,
    cpu_session, run_case, trajectory_summary)
from common.go2.base import Go2Base
from common.go2.world import DynamicCourse


class SeaNavTrialTests(unittest.TestCase):
    @unittest.skipUnless((DEFAULT_OUTPUT/'resources/nav.onnx').exists(), 'local author weight not downloaded')
    def test_history_retained_shield_and_lateral_action(self):
        path = DEFAULT_OUTPUT/'resources/nav.onnx'
        reference = cpu_session(str(path))
        policy = SeaNavPolicy(path)
        rays = np.full(41, 3.); rays[21:] = .4
        command, values = policy.step([0., 0., -1.], np.zeros(3), np.zeros(3), rays, [3., 0.])
        first = policy.history[-1].copy()
        np.testing.assert_array_equal(policy.history, np.tile(first, (10, 1)))
        original = reference.run(None, {'observations': policy.history.reshape(1, 550)})[0][0]
        np.testing.assert_allclose(values['safe'], original, atol=1e-6)
        self.assertGreater(values['cbf_delta'], .01)
        self.assertGreater(abs(command[1]), .1)
        filtered = policy.filtered.copy()
        policy.step([0., 0., -1.], [.1, .2, 0.], np.zeros(3), rays, [2.9, 0.])
        np.testing.assert_array_equal(policy.history[:-1], np.tile(first, (9, 1)))
        np.testing.assert_array_equal(policy.history[-1, 3:6], filtered)
        self.assertEqual(policy.budget()['command_columns'], ['forward', 'lateral', 'yaw'])

    def test_current_ray_geometry_excludes_robot(self):
        base = Go2Base(obstacles=[dict(name='test_wall', center=[2., 0.], half_size=[.2, .4], yaw=0.)])
        base.data.qpos[:3] = [0., 0., .445]
        base.data.qpos[3:7] = [1., 0., 0., 0.]
        mujoco.mj_forward(base.model, base.data)
        sensor = RaySensor(base, ['test_wall'])
        first = sensor.sample(base)
        self.assertAlmostEqual(first[20], 1.8)
        self.assertEqual(first[0], 3.)
        base.model.geom_pos[base.model.geom('test_wall').id, 0] = 2.4
        mujoco.mj_forward(base.model, base.data)
        self.assertAlmostEqual(sensor.sample(base)[20], 2.2)

    def test_passages_follow_task_axis_and_current_actor_geometry(self):
        course = DynamicCourse(dict(start=[0., 0., np.pi/2], goal=[0., 4., 0.], objects=[
            dict(name='moving', center=[0., 1.], half_size=[.2, .8], yaw=np.pi/2,
                 motion=dict(times=[0., 2.], offsets=[[0., 0.], [0., 1.3]]))]))
        arrays = dict(pose=np.array([[0., 0., np.pi/2], [0., 1.8, np.pi/2], [0., 2.4, np.pi/2]]),
            object_centers=np.array([[[0., 1.]], [[0., 1.]], [[0., 2.3]]]),
            time=np.array([0., 1., 2.]), cbf_delta=np.zeros(3), alpha=np.ones(3),
            rays=np.full((3, 41), 3.), true_speed_mps=np.ones(3))
        summary = trajectory_summary(arrays, course)
        self.assertEqual(summary['true_object_passages']['moving'],
            dict(first_tail_clear_s=1.02, reentries=1))
        self.assertEqual(summary['static_tail_clear_s'], {})

    def test_recording_schema_and_external_checkpoint_without_physics(self):
        """Synthetic body stubs test the export boundary, never navigation quality."""
        data = SimpleNamespace(time=3.5, xmat=np.eye(3).reshape(1, 9),
            qpos=np.zeros(19), mocap_pos=np.empty((0, 3)),
            sensor=lambda _: SimpleNamespace(data=np.zeros(3)))
        commands = [];initializations=[]
        def step(command, **kwargs):
            commands.append(np.asarray(command).copy())
            data.qpos[0] = 2.
            data.time += .02
        base = SimpleNamespace(data=data, base_id=0, set_friction=lambda _: None,
            prepare=lambda *args,**kwargs: initializations.append(kwargs['align_after_warmup']), step=step, audit=lambda: dict(platform='Go2'),
            measure=lambda: dict(x_m=2., y_m=0., yaw_rad=0., vx_mps=.8, vy_mps=.3,
                yaw_rate_rps=.2, speed_mps=.85, tilt_rad=0., height_m=.3))
        command = np.array([.8, .3, .2], np.float32)
        policy = SimpleNamespace(latency_ms=[.01], budget=lambda: dict(architecture='SEA-Nav'),
            step=lambda *args: (command, dict(safe=command, nominal=command, filtered=command,
                alpha=1., cbf_multiplier=0., cbf_delta=0.)))
        contact = SimpleNamespace(collided=False, contact_steps=0, contact_events=[])
        localization = SimpleNamespace(velocity_world=np.zeros(2),
            update=lambda *args: dict(pose=np.zeros(3), twist=np.zeros(2)))
        spec = dict(name='synthetic_export', start=[0., 0., 0.], goal=[4., 0., 0.],
            objects=[dict(name='wall', center=[.5, 1.], half_size=[.1, .1], yaw=0.)])
        external = Path('existing_resources/nav.onnx')
        module = 'channel_competition.sea_nav_trial.'
        with TemporaryDirectory() as directory, \
                patch(module+'Go2Base', return_value=base), \
                patch(module+'SeaNavPolicy', return_value=policy) as factory, \
                patch(module+'MovingWorld', return_value=contact), \
                patch(module+'Localization', return_value=localization), \
                patch(module+'RaySensor') as rays, \
                patch(module+'sensor_reading', return_value=(np.zeros(3), 0.)):
            rays.return_value.sample.return_value = np.full(41, 3.)
            row = run_case(Path(directory), spec, deadline=.1, nav_checkpoint=external,align_start=True)
            factory.assert_called_once_with(external)
            self.assertEqual(initializations,[True])
            self.assertTrue(row['align_start_after_warmup'])
            self.assertFalse((Path(directory)/'resources').exists())
            self.assertEqual(row['controller_kind'], 'sea_nav')
            self.assertEqual(row['command_columns'], ['forward', 'lateral', 'yaw'])
            self.assertFalse(row['landmark_observations_used'])
            self.assertEqual(row['true_object_passages']['wall']['first_tail_clear_s'], .02)
            self.assertEqual(row['video_frames'], 1)
            np.testing.assert_array_equal(commands[0], command)
            with np.load(row['source']) as arrays:
                for key in ('mode', 'visible', 'completion_distance_m', 'completion_speed_mps',
                        'video_qpos', 'video_time', 'video_mocap', 'object_names'):
                    self.assertIn(key, arrays.files)
                np.testing.assert_array_equal(arrays['command'], command[None])


if __name__ == '__main__':
    unittest.main()
