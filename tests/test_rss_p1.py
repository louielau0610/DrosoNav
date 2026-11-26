import numpy as np
import pytest
import torch
from dataclasses import asdict

from channel_competition.modern_baselines import cone_planes, orca_planes, project_velocity
from channel_competition.train_e2e import TrainingSchedule, new_model
from channel_competition.paper_benchmark import P0_ABLATIONS, CORE_ABLATIONS


@pytest.mark.parametrize("ablation", ["undirected_yield", "single_timescale"])
def test_retrain_matches_frozen_intervention(ablation):
    default = asdict(new_model("flynav_core").config)
    intervention = (P0_ABLATIONS | CORE_ABLATIONS)["core_" + ablation]
    assert asdict(new_model("flynav_core_retrain_" + ablation).config) == default | intervention


def test_projection_and_infeasibility():
    normals = np.array([[1., 1.], [1., 0.], [-1., 0.]])
    np.testing.assert_allclose(project_velocity(np.zeros(2), normals, np.array([2., 0., -.5])), [.5, 1.5])
    assert project_velocity(np.zeros(2), normals, np.array([2., 1., -.5])) is None


def test_orca_head_on_and_separating():
    p = np.array([[2., 0.], [2., 0.]])
    vel = np.array([[1., 0.], [-1., 0.]])
    normal, displacement = orca_planes(p, vel, np.array([.5, .5]), .1, 3.)
    assert displacement[0] > 0 > displacement[1]
    np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1.)
    tangent_speed = vel[0] + displacement[0] * normal[0]
    t_min = p[0] @ tangent_speed / (tangent_speed @ tangent_speed)
    assert np.linalg.norm(p[0] - t_min * tangent_speed) == pytest.approx(.5)


def test_cone_plane_matches_time_derivative():
    p = np.array([[1.3, -.8]])
    obs = np.array([[-.3, .1]])
    r, dt, arm = np.array([.5]), .1, -.235
    twist, command = np.array([.6, -.4]), np.array([.55, -.2])
    normal, bound = cone_planes(p, obs, r, twist, command, arm, dt)
    v, w = twist
    q = obs - [v, arm*w]
    a, angular = (command - twist) / dt
    acceleration = np.array([a - arm*w*w, v*w + arm*angular])

    def barrier(p, q):
        return (p*q).sum() + np.linalg.norm(q)*np.sqrt((p*p).sum() - r[0]**2)

    eps = 1e-6
    h = barrier(p, q)
    numerical = (barrier(p + eps*q, q - eps*acceleration) - h) / eps
    np.testing.assert_allclose(normal @ command - bound, numerical + h, atol=1e-5)


@pytest.mark.parametrize("name", ["gru_m2_matched", "cfc_m2_matched"])
def test_spatial_control_and_critic(name):
    schedule = TrainingSchedule()
    assert 5 * schedule.rounds * schedule.steps * schedule.batch == 2_129_920
    model = new_model(name)
    core = new_model("flynav_core")
    for layer in ("sensory", "directional"):
        reference = getattr(core, layer).state_dict()
        for key, value in getattr(model, layer).state_dict().items():
            torch.testing.assert_close(value, reference[key], rtol=0, atol=0)
    ego, objects = torch.zeros(1, 13), torch.zeros(1, 8, 13)
    ego[:, 0] = .8
    ego[:, 9:] = 1.
    state = model.initial(1)
    fields, direction = model.directional(ego, objects, model.sensory(ego, objects))
    assert fields.shape == (1, 4, 64)
    torch.testing.assert_close(direction.norm(dim=-1), torch.ones(1))
    mean, value, _, _ = model.policy(ego, objects, state)
    (mean.sum() + value.sum()).backward()
    assert model.directional.raw_hazard.grad is not None
    assert model.column_encoder.in_features == 22
    assert 1000 <= model.budget()["deployment_parameters"] <= 2000
    if name == "cfc_m2_matched":
        other = model.policy(ego, objects, state, dt=.3)[0]
        assert not torch.equal(other, mean)
