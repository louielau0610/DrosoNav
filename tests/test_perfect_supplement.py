import numpy as np
import torch
from dataclasses import asdict
from types import SimpleNamespace

from channel_competition.bio_navigation import BioNavigator
from channel_competition.gru_navigation import GRUNavigator
from channel_competition.modern_baselines import minimax_velocity, normalized_rows, regular_cone_planes
from channel_competition.policy_runtime import export_policy, PolicyRuntime
from channel_competition.train_e2e import new_model


def test_randinit_bounds_topology_and_seed():
    original = new_model("flynav_core_v2")
    models = []
    for seed in (101, 101, 202):
        torch.manual_seed(seed)
        models.append(new_model("flynav_core_v2_randinit"))
    left, repeat, other = [dict(m.named_parameters()) for m in models]
    assert models[0].budget() == original.budget()
    assert original.budget()["deployment_parameters"] == 912
    for name, weight in original.named_parameters():
        assert weight.shape == left[name].shape
        torch.testing.assert_close(left[name], repeat[name], rtol=0., atol=0.)
        if name != "log_std" and not name.startswith("critic."):
            assert not torch.equal(left[name], weight)
            assert not torch.equal(left[name], other[name])


def observed_inputs():
    g = torch.Generator().manual_seed(75)
    ego = torch.rand(1,13,generator=g)
    obj = torch.rand(1,8,13,generator=g)
    obj[...,7] = torch.tensor([1,1,0,1,0,1,0,1])
    return ego,obj


def test_track_set_action_and_state_permutation():
    torch.manual_seed(101)
    model = new_model("track_attn_gru_m2").eval()
    assert 15000 <= model.budget()["deployment_parameters"] <= 32000
    ego,obj = observed_inputs()
    overlapping = obj.clone()
    overlapping[..., :2] = 0
    overlapping[..., 8:10] = .5
    overlapping[..., 12] = 1
    for valid in (obj, overlapping, torch.zeros_like(obj)):
        state = tuple(torch.randn_like(a) for a in model.initial(1))
        ref = model.step(ego,valid,state)
        for _ in range(16):
            perm = valid[:,torch.randperm(8)].clone()
            invalid=perm[...,7]==0
            perm[invalid] = 10*torch.rand_like(perm[invalid])
            perm[...,7][invalid]=0
            result=model.step(ego,perm,state)
            for a,b in zip((ref[0],*ref[1]),(result[0],*result[1])):
                assert (a-b).abs().max().item() < 1e-6


def test_track_causal_navigator_and_export(tmp_path):
    model=new_model("track_attn_gru_m2").eval()
    ckpt=tmp_path/"actor.pt"
    torch.save(dict(architecture=model.architecture,parameters=asdict(model.p),model=model.state_dict()),ckpt)
    path=tmp_path/"actor.onnx"
    export_policy(model,path,telemetry=False)
    import onnx
    onnx.checker.check_model(str(path))
    runtime=PolicyRuntime(path,model.recurrent_state_names,"openvino")
    assert runtime.inputs.issubset({"objects","ego","prior_gru_hidden","dt","intent_noise"})
    pose=np.zeros(3)
    course=SimpleNamespace(goal=np.array([5.,0.,0.]),limits=[-2.,8.,-3.,3.])
    # This map has only the permitted goal and boundaries. The causal track adapter has no world API.
    nav=GRUNavigator(course,ckpt,path,backend="openvino")
    assert type(nav).observation is BioNavigator.observation
    nav.command(pose,np.zeros(2),.01,SimpleNamespace(tracks={}),0)
    ego,obj=observed_inputs()
    states=[model.initial(1),model.initial(1)]
    for _ in range(4):
        expected,states[0],_=model.step(ego,obj,states[0])
        fixed=states[1]
        original,prior_next,_=runtime.step(ego,obj,fixed,.1,torch.zeros(1,1),())
        actual,states[1],_=runtime.step(ego,obj[:,torch.randperm(8)],fixed,.1,torch.zeros(1,1),())
        for a,b in zip((original,*prior_next),(actual,*states[1])):
            assert (a-b).abs().max().item()<1e-6
        torch.testing.assert_close(expected,actual,rtol=1e-4,atol=1e-5)


def test_orca_minimax_fallback_and_bounds():
    # u >= .8, u <= .2 -> unique minimax u=.5; v is free to follow the preference.
    n=np.array([[1.,0.],[-1.,0.]])
    for factor in (1.,7.):
        out=minimax_velocity(np.array([.9,.4]),np.ones(2),np.array([0.,-.3]),np.array([1.,.6]),
                             n*np.array([[factor],[1.]]),np.array([.8*factor,-.2]))
        np.testing.assert_allclose(out,[.5,.4],atol=2e-8)


def test_calibrated_cone_row_and_slack_units():
    p=np.array([[1.2,-.4]])
    obs=np.array([[-.2,.14]])
    r=np.array([.38])
    twist=np.array([.5,-.1])
    cmd=np.array([.53,-.18])
    arm,dt,gain=.23,.1,1.5
    n,b=regular_cone_planes(p,obs,r,twist,cmd,arm,dt,gain)
    q=obs-twist*np.array([1.,arm])
    v,w=twist
    acc=(cmd-twist)/dt
    acc=np.array([acc[0]-arm*w*w,v*w+arm*acc[1]])
    def h(p,q):
        return (p*q).sum()+(np.sqrt((q*q).sum()+.01**2)-.01)*np.sqrt((p*p).sum()-r[0]**2)
    eps=1e-7
    numerical=(h(p+eps*q,q-eps*acc)-h(p,q))/eps+gain*h(p,q)
    np.testing.assert_allclose(n@cmd-b,numerical,atol=1e-6)
    a,rhs=normalized_rows(n,b,np.array([1.,arm]))
    a2,rhs2=normalized_rows(10*n,10*b,np.array([1.,arm]))
    np.testing.assert_allclose((a@cmd-rhs),(a2@cmd-rhs2))


def test_bc_ppo_ft_actor_schedule_and_fixed_budget():
    from channel_competition.train_e2e import (
        BC_PPO_FT, TrainingSchedule, adjust_actor_rate, anneal, create_optimizer,
        method_schedule, optimizer_steps,
    )
    for method, base in BC_PPO_FT.items():
        original = TrainingSchedule(rounds=40)
        cfg = method_schedule(method, original)
        assert asdict(cfg) == (asdict(original) | {"actor_lr_factor": .3})
        assert method_schedule(base + "_bc_ppo", original).actor_lr_factor == 3.
        rounds = 5 * cfg.rounds
        assert (rounds, rounds * cfg.batch * cfg.steps, rounds * optimizer_steps(cfg)) == (200, 3276800, 12800)
        opt = create_optimizer(new_model(method), cfg, torch.device("cpu"), method=method)
        actor, critic = opt.param_groups
        for index in range(1, 201):
            fraction = (index - 1) / 199
            anneal(opt, cfg, fraction, round_index=index)
            cosine = .12 + .88 * (1 + np.cos(np.pi * fraction)) / 2
            np.testing.assert_allclose(critic["lr"], 1e-3 * cosine)
            np.testing.assert_allclose(actor["lr"], 3e-4 * (index / 5 if index <= 5 else cosine))
            adjust_actor_rate(opt, .001)
            assert actor["kl_scale"] == 1.
        adjust_actor_rate(opt, .05)
        adjust_actor_rate(opt, .001)
        assert actor["kl_scale"] == .8
        for _ in range(20):
            adjust_actor_rate(opt, .05)
        assert actor["kl_scale"] == .12
