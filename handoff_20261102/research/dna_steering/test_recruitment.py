"""Synthetic numerical checks only; no training, test split or research scores."""
import unittest
import numpy as np
from .envs import Config, scenarios
from .controllers import Controller, INITIAL
from .evaluate import rollout_policy, objective_v2
from .recruitment_models import Recruitment, KINDS, ABLATIONS, bounds, initial, expand, policy
from .recruitment_worlds import worlds
from .recruitment_experiment import PopulationObjective


class RecruitmentTests(unittest.TestCase):
    def test_common_differential_realization_is_exact(self):
        c = Config()
        p = initial("recruitment")
        a, b = [Recruitment(kind, p, 4, c) for kind in ("recruitment", "algebraic")]
        rng = np.random.default_rng(17)
        for _ in range(90):
            e = rng.uniform(-3., 3., 4)
            obs = np.column_stack([np.sin(e), np.cos(e), rng.normal(size=4), rng.normal(size=4), np.ones(4)])
            np.testing.assert_allclose(a.act(obs), b.act(obs), atol=2e-13, rtol=0.)

    def test_mirror_symmetry_and_bounded_recruitment(self):
        c = Config()
        p = initial("recruitment")
        a, b = Recruitment("recruitment", p, 1, c), Recruitment("recruitment", p, 1, c)
        for i in range(100):
            e, omega = np.sin(i/11)*2., np.cos(i/13)
            obs = np.array([[np.sin(e), np.cos(e), omega, .3, .2]])
            mirror = obs*np.array([-1, 1, -1, -1, 1])
            np.testing.assert_allclose(a.act(obs), -b.act(mirror), atol=1e-13, rtol=0.)
            self.assertTrue(np.all((a.r >= 0.) & (a.r <= 1.)))

    def test_zero_residual_preserves_shared_pid(self):
        c = Config()
        p = initial("recruitment")
        p[5] = 0.
        a, b = Recruitment("recruitment", p, 1, c), Controller("pid", INITIAL["pid"], 1, c)
        for e in np.linspace(-1., 1., 25):
            obs = np.array([[np.sin(e), np.cos(e), .2, .1, .2]])
            np.testing.assert_allclose(a.act(obs), b.act(obs), atol=1e-13, rtol=0.)

    def test_batch_objective_matches_existing_rollout(self):
        c = Config(duration=.3)
        w = scenarios(seed=919, per_family=1, config=c)
        # An explicitly synthetic short fixture, not the proposed benchmark.
        w["target"][:] += .5
        for kind in KINDS:
            a = initial(kind)
            limits = np.array(bounds(kind))
            b = .9*a+.1*limits.mean(axis=1)
            scores = PopulationObjective(kind, w, c)(np.column_stack([a, b]))
            for index, p in enumerate((a, b)):
                trace = rollout_policy(policy(kind, expand(kind, p), 3, c), w, c)
                self.assertAlmostEqual(scores[index], objective_v2(trace, w, c), places=11)

    def test_active_ablation_coordinates_and_world_contract(self):
        for kind, fixed in ABLATIONS.items():
            active = initial(kind)
            self.assertEqual(len(active), len(bounds(kind)))
            p = expand(kind, active)
            for i, value in fixed.items():
                self.assertEqual(p[i], value)
        # Only training fixtures are instantiated here; final splits remain unopened.
        w = worlds("train", per_condition=1)
        self.assertEqual(len(set(w["condition"])), 6)
        self.assertEqual(w["target"].shape, (600, 6))
        self.assertTrue(np.all(w["event_end"] < w["t"][-1]))


if __name__ == "__main__":
    unittest.main()
