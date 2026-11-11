"""Sensor causality, encoder kinematics and Pareto tradeoff preservation."""
import unittest
import mujoco
import numpy as np

from common.sp.control import Go2Plant
from common.sp.sensory import forward_kinematics,SharedSensing,SensingParameters
from active_disturbance.sp_role_feedback import RoleFeedback,RoleParameters,CoordinationParameters
from active_disturbance.sp_coordination import nondominated


class CoordinationTests(unittest.TestCase):
    def test_pareto_preserves_tradeoffs_and_stability_dimension(self):
        points=[[1.,3.,1.],[2.,2.,1.],[3.,1.,1.],[3.,3.,1.],[1.,2.,2.]]
        self.assertEqual(nondominated(points),[0,1,2,4])

    def test_encoder_kinematics_matches_robot_geometry(self):
        plant=Go2Plant(); plant.reset()
        q=np.array([[.1,.8,-1.7],[-.1,1.,-1.5],[.15,.7,-1.9],[-.12,.9,-1.8]])
        plant.data.qpos[plant.qadr]=q; mujoco.mj_forward(plant.model,plant.data)
        np.testing.assert_allclose(forward_kinematics(q),plant.feet(),atol=1e-10)

    def test_imu_latency_and_stationary_estimate(self):
        plant=Go2Plant(); plant.reset(); q=plant.data.qpos[plant.qadr]
        observer=SharedSensing(1,SensingParameters(accelerometer_std=0.,gyro_std=0.))
        args=(q,np.zeros((4,3)),np.array([0.,0.,9.81]))
        phase=np.array([.3,.8,.8,.3])
        first=observer.update(*args,np.zeros(3),phase)
        second=observer.update(*args,np.array([1.,0.,0.]),phase)
        third=observer.update(*args,np.zeros(3),phase)
        fourth=observer.update(*args,np.zeros(3),phase)
        np.testing.assert_allclose(first['velocity'],0.,atol=1e-12)
        np.testing.assert_array_equal(second['gyro'],0.)
        np.testing.assert_array_equal(third['gyro'],0.)
        self.assertEqual(fourth['gyro'][0],1.)

    def test_shared_body_feedback_uses_stance_and_correct_velocity_sign(self):
        module=RoleFeedback('base',RoleParameters(),coordination=CoordinationParameters(mode='estimated',body_gain=.1))
        q=np.zeros((4,3)); ones=np.ones((4,3)); phase=np.zeros(4)
        body=dict(contact=np.array([1.,0.,1.,0.]),velocity=np.array([.2,0.,0.]),desired_speed=.1)
        module.observe(q,q,phase,np.zeros(4),q,body)
        module.correct(np.full((4,2),.5),q,q,ones,np.zeros(4),1.5)
        np.testing.assert_allclose(module.last['body_shift'],[.01,0.,.01,0.])
        np.testing.assert_array_equal(module.last['local_shift'],0.)


if __name__=='__main__':
    unittest.main()
