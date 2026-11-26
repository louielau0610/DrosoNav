import numpy as np
import pytest
import torch

from channel_competition.flynav_core import load_core
from channel_competition.modern_baselines import box_discs, soft_velocity
from channel_competition.rss_compute_audit import MODELS, PARAMETERS, ClassicalNavigator, CompiledMPPI
from tests.test_flynav_core import observation
from types import SimpleNamespace


def test_default_ablation_flags_preserve_frozen_recurrent_step():
    path = MODELS / "flynav_core_s101.pt"
    base, _ = load_core(path)
    explicit, _ = load_core(path, dict(no_pfl3_ablation=False, no_mutual_inhibition_ablation=False,
                                       no_self_excitation_ablation=False))
    left, right = base.initial(1), explicit.initial(1)
    with torch.no_grad():
        for y in (-1.2, -.2, .5):
            inputs = observation(y=y)
            action, left, trace = base.step(*inputs, left)
            other, right, telemetry = explicit.step(*inputs, right)
            assert all(torch.equal(a,b) for a,b in zip((action,*left),(other,*right)))
            assert all(torch.equal(trace[k],telemetry[k]) for k in trace)


def test_pfl3_aligned_slope_matches_autograd():
    model, _ = load_core(MODELS/"flynav_core_s101.pt")
    ego, _ = observation()
    ego = ego.repeat(3, 1)
    ego[:, 8] = torch.tensor([.05, .5, 1.])
    theta = torch.zeros(3, requires_grad=True)
    direction = torch.stack((theta.cos(),theta.sin()), -1)
    steering, advance, _, _ = model.goal(ego,direction)
    slope, = torch.autograd.grad(steering[:, 0].sum(),theta)
    linear = model.linear_goal_steering(ego,torch.ones_like(direction),advance)
    torch.testing.assert_close(linear[:, 0],slope,rtol=2e-6,atol=1e-7)
    assert torch.equal(linear[:, 1],-linear[:, 0])


@pytest.mark.parametrize("flag,gain", [("no_mutual_inhibition_ablation","raw_opponent"),
                                      ("no_self_excitation_ablation","raw_self")])
def test_motor_intervention_equals_zeroing_only_selected_gain(flag,gain):
    path = MODELS/"flynav_core_s101.pt"
    base,_ = load_core(path)
    assert all(not getattr(base.config,name) for name in
               ("no_pfl3_ablation","no_self_excitation_ablation","no_mutual_inhibition_ablation"))
    variant,_ = load_core(path,{flag:True})
    ego,objects = observation()
    with torch.no_grad():
        state = list(base.initial(1))
        state[2][:,0] = .7
        state[2][:,1] = -.3
        original = base.step(ego,objects,state)[1][2]
        getattr(base.motor,gain).fill_(-1000.)
        expected = base.step(ego,objects,state)
        actual = variant.step(ego,objects,state)
        assert not torch.equal(original,actual[1][2])
        for x,y in zip((expected[0],*expected[1]), (actual[0],*actual[1])):
            assert torch.equal(x,y)


def test_wall_disc_cover_and_conflicting_soft_planes():
    centers,radii,_ = box_discs(np.array([[0,0,1.5,.11,0,0,0]]))
    assert max(radii) <= .14
    for x in np.linspace(-1.5,1.5,40):
        assert np.min(np.linalg.norm(centers-[x,.11],axis=1)-radii) <= 1e-12
    normals=np.array([[1.,0.],[-1.,0.]])
    command,slack=soft_velocity(np.array([1.,0.]),np.ones(2),np.full(2,-.1),np.full(2,.1),normals,np.ones(2),10.)
    np.testing.assert_allclose(command,[0.,0.],atol=1e-8)
    assert slack == pytest.approx(1.)


def test_compiled_mppi_matches_frozen_cost_gaps_and_command():
    torch.set_num_threads(1)
    course=SimpleNamespace(goal=np.array([4.,0.,0.]),limits=[-1.,6.,-2.,2.])
    options=dict(parameters=PARAMETERS | dict(mppi_samples=64))
    base=ClassicalNavigator(course,"mppi",**options)
    other=CompiledMPPI(course,"mppi",engine="torchscript",**options)
    base.route=other.route=np.array([[0.,0.],[1.,.2],[4.,0.]])
    pose=np.array([.1,.3,.2])
    twist=np.array([.3,-.1])
    boxes=np.array([[1.,.2,.2,.5,.4,0.,.1,.05]])
    controls=np.random.default_rng(3).uniform(-.8,.8,(64,40,2))
    expected=base.rollout(pose,twist,controls,boxes,True)
    compiled=other.rollout(pose,twist,controls,boxes,True)
    np.testing.assert_allclose(compiled[2],expected[2],rtol=0,atol=1e-5)
    np.testing.assert_allclose(other.cost,base.trajectory_cost(pose,controls,*expected),rtol=0,atol=1e-5)
    np.testing.assert_allclose(other.mppi(pose,twist,boxes)[0],base.mppi(pose,twist,boxes)[0],rtol=0,atol=1e-5)
