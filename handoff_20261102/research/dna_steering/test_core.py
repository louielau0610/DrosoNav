"""Focused scientific-integrity checks, not a broad repository audit."""
import unittest
import numpy as np
from .envs import Config, HeadingPlant, scenarios, wrap
from .controllers import Controller, INITIAL
from .evaluate import rollout, settle_time


class ControlTests(unittest.TestCase):
    def test_wrap_and_sign(self):
        np.testing.assert_allclose(wrap([np.pi,-np.pi,3*np.pi]),[np.pi]*3)
        self.assertLess(float(wrap(np.pi+0.01)),0)
        c=Config()
        for kind in INITIAL:
            policy=Controller(kind,INITIAL[kind],2,c)
            e=np.array([0.5,-0.5])
            u=policy.act(np.column_stack([np.sin(e),np.cos(e),np.zeros((2,3))]))
            self.assertGreater(u[0],0); self.assertLess(u[1],0)

    def test_actuator_delay_and_inertia(self):
        c=Config(); w=scenarios(per_family=1,config=c)
        w["delay"][:]=2; w["disturbance"][:]=0
        plant=HeadingPlant(w,c)
        old=plant.theta.copy()
        np.testing.assert_array_equal(plant.step(np.full(3,100.),0),0)
        np.testing.assert_array_equal(plant.step(np.full(3,100.),1),0)
        executed=plant.step(np.full(3,100.),2)
        np.testing.assert_allclose(executed,c.slew*c.dt)
        np.testing.assert_allclose(plant.omega,c.dt*w["k"]*executed/w["J"])
        np.testing.assert_allclose(plant.theta,old)
        self.assertTrue(np.all(plant.command<=c.u_max))
        for i in range(3,25):
            plant.step(np.full(3,100.),i)
        np.testing.assert_allclose(plant.command,c.u_max)

    def test_seed_and_future_independence(self):
        c=Config(duration=4); a=scenarios(per_family=2,config=c); b=scenarios(per_family=2,config=c)
        for key in ["target","heading_noise","J"]:
            np.testing.assert_array_equal(a[key],b[key])
        full=scenarios()
        steps=full["amplitude"][full["family"]=="step"]
        for degrees in [20,60,100,170]:
            self.assertTrue(np.any(np.isclose(steps,np.deg2rad(degrees))))
            self.assertTrue(np.any(np.isclose(steps,-np.deg2rad(degrees))))
        b["target"][100:]=wrap(b["target"][100:]+1)
        b["disturbance"][100:]+=2
        for kind in INITIAL:
            ta=rollout(kind,INITIAL[kind],a,c); tb=rollout(kind,INITIAL[kind],b,c)
            np.testing.assert_array_equal(ta["command"][:100],tb["command"][:100])

    def test_fast_transient_slow_sustained_and_metrics(self):
        c=Config(); policy=Controller("bio",INITIAL["bio"],1,c)
        obs=np.array([[np.sin(.1),np.cos(.1),0,0,.2]])
        peak=0
        for _ in range(600):
            policy.act(obs); peak=max(peak,float(policy.fast[0]))
        self.assertGreater(peak,.01); self.assertLess(abs(policy.fast[0]),1e-8)
        self.assertGreater(policy.slow[0],.1)
        self.assertIsNone(settle_time(np.ones(100),0,.02,.05))
        self.assertEqual(settle_time(np.r_[np.ones(20),np.zeros(80)],0,.02,.05),.4)


if __name__ == "__main__":
    unittest.main()
