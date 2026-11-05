"""E2 neural architectures and NumPy rollout policies for unknown single-leg efficacy adaptation.

Compares:
- functional_ff (161p, InterfacePolicy 'functional_state', memoryless per-leg)
- functional_memory (181p, InterfacePolicy 'functional_memory', 1-step per-leg history)
- generic_memory (181p, InterfacePolicy 'generic_memory', 1-step per-leg history, unaligned)
- generic_gru (170p, OrdinaryGRU, per-leg GRU history, unaligned)
- generic_cross_gru (206p, CrossLegGRU, shared cross-leg history GRU, unaligned)
- functional_pooled_memory (221p, FunctionalPooledPolicy, functional coords + 4 raw cross-leg pooled features)
- ter_efficacy_recruitment (221p, TERPolicy, parameter-matched 221p functional coords + 4 explicit causal action-outcome efficacy features & bounded cross-leg recruitment)
"""
import numpy as np
import torch
from torch import nn
from ..policy import InterfacePolicy
from .e0_models import OrdinaryGRU, weights_numpy
from .e2_world import CausalEfficacyTracker

PARTNER_IDX = [1, 0, 3, 2]
CONTRA_0 = [2, 2, 0, 0]
CONTRA_1 = [3, 3, 1, 1]

# (kind, teacher_mode, description)
E2_METHODS = {
    "functional_ff": ("functional_state", "adaptive", "Functional FF 161p (memoryless, per-leg)"),
    "functional_memory": ("functional_memory", "adaptive", "Functional Memory 181p (per-leg history)"),
    "generic_memory": ("generic_memory", "adaptive", "Generic Memory 181p (per-leg history, unaligned)"),
    "generic_gru": ("gru", "adaptive", "Generic GRU 170p (per-leg GRU, unaligned)"),
    "generic_cross_gru": ("cross_gru", "adaptive", "Generic Cross-Leg GRU 206p (shared leg summary, unaligned)"),
    "functional_pooled_memory": ("functional_pooled", "adaptive", "Functional Pooled Memory 221p (raw cross-leg state/action pool)"),
    "ter_efficacy_recruitment": ("ter", "adaptive", "TER Efficacy Recruitment 221p (causal eta attribution + routing)"),
}


class CrossLegGRU(nn.Module):
    """206-parameter shared-leg GRU receiving 4 cross-leg summary features without functional coordinates."""
    def __init__(self, seeds):
        super().__init__()
        self.seeds = list(seeds)
        self.nseeds = len(seeds)
        self.kind = "cross_gru"
        self.legs = 4
        groups = [[] for _ in range(6)]
        for seed in seeds:
            torch.manual_seed(seed)
            cell = nn.GRUCell(17, 3)
            head = nn.Linear(3, 2)
            for group, value in zip(
                groups,
                (cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh, head.weight, head.bias),
            ):
                group.append(value.detach().clone())
        for name, values in zip(("wi", "wh", "bi", "bh", "wo", "bo"), groups):
            setattr(self, name, nn.Parameter(torch.stack(values)))
        self.side = torch.tensor([1.0, 1.0, -1.0, -1.0])[None, None, :, None]
        self.state = None
        self.hidden = None

    def reset(self, n):
        self.batch = n // self.nseeds
        device = self.wi.device
        self.state = torch.tensor([1.0, 0.0], device=device).expand(self.nseeds, self.batch, 4, 2).clone()
        self.hidden = torch.zeros(self.nseeds, self.batch, 4, 3, device=device)

    def forward(self, obs):
        g = obs[0].reshape(self.nseeds, self.batch, 7)
        local = obs[1].reshape(self.nseeds, self.batch, 4, 5)
        prev = self.state  # (S, B, 4, 2)
        q = local[..., 0:1]  # (S, B, 4, 1)
        partner_q = q[:, :, PARTNER_IDX, :]
        partner_prev = prev[:, :, PARTNER_IDX, :]
        contra_q = 0.5 * (q[:, :, CONTRA_0, :] + q[:, :, CONTRA_1, :])
        x = torch.cat(
            [
                g[:, :, None].expand(-1, -1, 4, -1),
                local,
                self.side.to(g.device).expand(self.nseeds, self.batch, -1, -1),
                partner_q,
                partner_prev,
                contra_q,
            ],
            -1,
        )
        shape = x.shape[:-1]
        x = x.reshape(self.nseeds, -1, 17)
        h = self.hidden.reshape(self.nseeds, -1, 3)
        gi = torch.bmm(x, self.wi.transpose(1, 2)) + self.bi[:, None]
        gh = torch.bmm(h, self.wh.transpose(1, 2)) + self.bh[:, None]
        ir, iz, inn = gi.chunk(3, -1)
        hr, hz, hn = gh.chunk(3, -1)
        reset = torch.sigmoid(ir + hr)
        update = torch.sigmoid(iz + hz)
        h = (1.0 - update) * torch.tanh(inn + reset * hn) + update * h
        self.hidden = h.reshape(*shape, 3)
        self.state = torch.sigmoid(torch.bmm(h, self.wo.transpose(1, 2)) + self.bo[:, None]).reshape(*shape, 2)
        self.activity = self.state.reshape(-1, 4, 2)
        short, extend = self.state.unbind(-1)
        return (-0.03 * short + (0.03 - 0.03 * short + 0.04 * extend) * local[..., 4]).reshape(-1, 4)

    clip_gradients = InterfacePolicy.clip_gradients
    single_weights = InterfacePolicy.single_weights


class FunctionalPooledPolicy(nn.Module):
    """221-parameter functional-coordinate policy with 4 raw cross-leg pooled state/action features."""
    def __init__(self, seeds, legs=4):
        super().__init__()
        self.kind = "functional_pooled"
        self.seeds = list(seeds)
        self.nseeds = len(seeds)
        self.legs = legs
        self.feedforward = False
        weights = [[], [], [], []]
        for seed in seeds:
            torch.manual_seed(seed)
            first, last = nn.Linear(20, 10), nn.Linear(10, 1)
            for group, value in zip(weights, (first.weight, first.bias, last.weight, last.bias)):
                group.append(value.detach().clone())
        self.w1, self.b1, self.w2, self.b2 = [nn.Parameter(torch.stack(v)) for v in weights]
        self.side = torch.tensor([1.0, 1.0, -1.0, -1.0])[None, None, :, None]
        self.role = torch.tensor([-1.0, 1.0])[None, None, None, :]
        self.state = None

    def reset(self, n):
        self.batch = n // self.nseeds
        device = self.w1.device
        self.state = torch.tensor([1.0, 0.0], device=device).expand(self.nseeds, self.batch, self.legs, 2).clone()

    def net(self, x):
        shape = x.shape
        x = x.reshape(self.nseeds, -1, shape[-1])
        hidden = torch.tanh(torch.bmm(x, self.w1.transpose(1, 2)) + self.b1[:, None])
        values = torch.sigmoid(torch.bmm(hidden, self.w2.transpose(1, 2)) + self.b2[:, None])
        return values.reshape(*shape[:-1], self.w2.shape[1])

    def forward(self, obs):
        g = obs[0].reshape(self.nseeds, self.batch, 7)
        local = obs[1].reshape(self.nseeds, self.batch, self.legs, 5)
        shape = (self.nseeds, self.batch, self.legs, 2)
        side = self.side.to(g.device).expand(shape)
        role = self.role.to(g.device).expand(shape)
        expand = lambda a: a[:, :, None, None].expand(shape)
        loc = local[:, :, :, None].expand(-1, -1, -1, 2, -1)
        direction = -side * role
        previous = self.state

        # 4 raw cross-leg pooled features (partner q, partner previous same-role, contra mean q, contra mean previous same-role)
        q_leg = loc[..., 0]  # (S, B, 4, 2)
        partner_q = q_leg[:, :, PARTNER_IDX, :]
        partner_prev = previous[:, :, PARTNER_IDX, :]
        contra_q = 0.5 * (q_leg[:, :, CONTRA_0, :] + q_leg[:, :, CONTRA_1, :])
        contra_prev = 0.5 * (previous[:, :, CONTRA_0, :] + previous[:, :, CONTRA_1, :])

        features = [
            expand(g[..., 0]) * direction,
            expand(g[..., 4]) * direction,
            expand(g[..., 6]) * role,
            expand(g[..., 1]),
            loc[..., 1],
            loc[..., 2],
            loc[..., 3],
            loc[..., 4],
            side,
            role,
            loc[..., 0],
            expand(g[..., 2]),
            expand(g[..., 5]),
            expand(g[..., 3]),
            previous,
            previous.flip(-1),
            partner_q,
            partner_prev,
            contra_q,
            contra_prev,
        ]
        values = self.net(torch.stack(features, -1)).squeeze(-1)
        self.state = values
        self.activity = values.reshape(-1, self.legs, 2)
        short, extend = values.unbind(-1)
        return (-0.03 * short + (0.03 - 0.03 * short + 0.04 * extend) * local[..., 4]).reshape(-1, self.legs)

    clip_gradients = InterfacePolicy.clip_gradients
    single_weights = InterfacePolicy.single_weights


def compute_ter_features_torch(previous, eta_s, eta_p, role):
    """Compute the 4 explicit TER efficacy-recruitment features in Torch.

    previous: (S, B, 4, 2)
    eta_s, eta_p: (S, B, 4)
    role: (S, B, 4, 2) with [-1, +1] for [S, P]
    """
    def_s = ((0.82 - eta_s) / 0.72).clamp(0.0, 1.0)  # (S, B, 4)
    def_p = ((0.82 - eta_p) / 0.72).clamp(0.0, 1.0)  # (S, B, 4)
    def_both = torch.stack([def_s, def_p], dim=-1)  # (S, B, 4, 2)

    s_prev = previous[..., 0]  # (S, B, 4)
    p_prev = previous[..., 1]  # (S, B, 4)
    ext_drive = (0.5 * (1.0 - s_prev) + 0.67 * p_prev).clamp(0.0, 1.2)
    brk_drive = ((s_prev - 0.30) / 0.55).clamp(0.0, 1.2)

    # 1. Self channel deficit weighted by previous channel activity
    f_self = def_both * previous

    # 2. Ipsilateral partner unmet demand (for S channel: partner braking shortfall; for P channel: partner propulsive shortfall)
    partner_prop_unmet = def_p[:, :, PARTNER_IDX] * ext_drive[:, :, PARTNER_IDX]
    partner_brk_unmet = def_s[:, :, PARTNER_IDX] * brk_drive[:, :, PARTNER_IDX]
    f_partner = torch.stack([partner_brk_unmet - 0.8 * partner_prop_unmet, partner_prop_unmet - 0.5 * partner_brk_unmet], dim=-1)

    # 3. Contralateral propulsive unmet demand (signed by -role so inner legs boost S and outer legs boost P)
    contra_prop = 0.5 * (
        def_p[:, :, CONTRA_0] * ext_drive[:, :, CONTRA_0]
        + def_p[:, :, CONTRA_1] * ext_drive[:, :, CONTRA_1]
    )
    f_contra_p = contra_prop[..., None].expand_as(role) * (-role)

    # 4. Contralateral braking unmet demand (signed by +role so outer legs boost P and reduce S when inner leg fails to brake)
    contra_brk = 0.5 * (
        def_s[:, :, CONTRA_0] * brk_drive[:, :, CONTRA_0]
        + def_s[:, :, CONTRA_1] * brk_drive[:, :, CONTRA_1]
    )
    f_contra_s = contra_brk[..., None].expand_as(role) * role

    return f_self, f_partner, f_contra_p, f_contra_s


class TERPolicy(nn.Module):
    """221-parameter TER policy: Functional coordinates + Causal Action-Outcome Efficacy Memory + Cross-Leg Routing.

    Exact same (20 -> 10 -> 1) = 221 parameter count as FunctionalPooledPolicy.
    """
    def __init__(self, seeds, legs=4):
        super().__init__()
        self.kind = "ter"
        self.seeds = list(seeds)
        self.nseeds = len(seeds)
        self.legs = legs
        self.feedforward = False
        weights = [[], [], [], []]
        for seed in seeds:
            torch.manual_seed(seed)
            first, last = nn.Linear(20, 10), nn.Linear(10, 1)
            for group, value in zip(weights, (first.weight, first.bias, last.weight, last.bias)):
                group.append(value.detach().clone())
        self.w1, self.b1, self.w2, self.b2 = [nn.Parameter(torch.stack(v)) for v in weights]
        self.side = torch.tensor([1.0, 1.0, -1.0, -1.0])[None, None, :, None]
        self.role = torch.tensor([-1.0, 1.0])[None, None, None, :]
        self.state = None
        self.eta_s = None
        self.eta_p = None
        self.intervention = None

    def reset(self, n):
        self.batch = n // self.nseeds
        device = self.w1.device
        self.state = torch.tensor([1.0, 0.0], device=device).expand(self.nseeds, self.batch, self.legs, 2).clone()
        self.eta_s = torch.ones(self.nseeds, self.batch, self.legs, device=device)
        self.eta_p = torch.ones(self.nseeds, self.batch, self.legs, device=device)

    def net(self, x):
        shape = x.shape
        x = x.reshape(self.nseeds, -1, shape[-1])
        hidden = torch.tanh(torch.bmm(x, self.w1.transpose(1, 2)) + self.b1[:, None])
        values = torch.sigmoid(torch.bmm(hidden, self.w2.transpose(1, 2)) + self.b2[:, None])
        return values.reshape(*shape[:-1], self.w2.shape[1])

    def forward(self, obs, eta_s=None, eta_p=None):
        g = obs[0].reshape(self.nseeds, self.batch, 7)
        local = obs[1].reshape(self.nseeds, self.batch, self.legs, 5)
        shape = (self.nseeds, self.batch, self.legs, 2)
        side = self.side.to(g.device).expand(shape)
        role = self.role.to(g.device).expand(shape)
        expand = lambda a: a[:, :, None, None].expand(shape)
        loc = local[:, :, :, None].expand(-1, -1, -1, 2, -1)
        direction = -side * role
        previous = self.state

        es = self.eta_s if eta_s is None else eta_s.reshape(self.nseeds, self.batch, self.legs)
        ep = self.eta_p if eta_p is None else eta_p.reshape(self.nseeds, self.batch, self.legs)
        if self.intervention == "no_eta":
            es = torch.ones_like(es)
            ep = torch.ones_like(ep)
        elif self.intervention == "scrambled_leg":
            es = es[:, :, [2, 3, 0, 1]]
            ep = ep[:, :, [2, 3, 0, 1]]

        f_self, f_partner, f_contra_p, f_contra_s = compute_ter_features_torch(previous, es, ep, role)

        features = [
            expand(g[..., 0]) * direction,
            expand(g[..., 4]) * direction,
            expand(g[..., 6]) * role,
            expand(g[..., 1]),
            loc[..., 1],
            loc[..., 2],
            loc[..., 3],
            loc[..., 4],
            side,
            role,
            loc[..., 0],
            expand(g[..., 2]),
            expand(g[..., 5]),
            expand(g[..., 3]),
            previous,
            previous.flip(-1),
            f_self,
            f_partner,
            f_contra_p,
            f_contra_s,
        ]
        values = self.net(torch.stack(features, -1)).squeeze(-1)
        self.state = values
        self.activity = values.reshape(-1, self.legs, 2)
        short, extend = values.unbind(-1)
        return (-0.03 * short + (0.03 - 0.03 * short + 0.04 * extend) * local[..., 4]).reshape(-1, self.legs)

    clip_gradients = InterfacePolicy.clip_gradients
    single_weights = InterfacePolicy.single_weights


class E2NumpyPolicy:
    """Fast NumPy physical rollout policy supporting all 7 E2 architectures and TER causal ablations."""
    def __init__(self, kind, weights, intervention=None):
        self.kind = kind
        self.w = {k: np.asarray(v, dtype=np.float32)[0] for k, v in weights.items()}
        self.side = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float32)[:, None]
        self.role = np.array([-1.0, 1.0], dtype=np.float32)[None, :]
        self.intervention = intervention
        self.fault_leg = -1
        self.tracker = CausalEfficacyTracker()
        self.reset()

    def reset(self, n=1):
        self.state = np.tile(np.array([1.0, 0.0], dtype=np.float32), (4, 1))
        self.state_no_eta = np.tile(np.array([1.0, 0.0], dtype=np.float32), (4, 1))
        self.hidden = np.zeros((4, 3), dtype=np.float32)
        self.tracker.reset()
        self.eta_s = np.ones(4, dtype=np.float32)
        self.eta_p = np.ones(4, dtype=np.float32)

    def _forward_ter_features(self, g, local, prev_state, es, ep):
        side = np.broadcast_to(self.side, (4, 2))
        role = np.broadcast_to(self.role, (4, 2))
        expand = lambda a: np.broadcast_to(np.float32(a), (4, 2))
        loc = np.broadcast_to(local[:, None, :], (4, 2, 5))
        direction = -side * role

        def_s = np.clip((0.82 - es) / 0.72, 0.0, 1.0)
        def_p = np.clip((0.82 - ep) / 0.72, 0.0, 1.0)
        def_both = np.stack([def_s, def_p], axis=-1)

        s_prev = prev_state[:, 0]
        p_prev = prev_state[:, 1]
        ext_drive = np.clip(0.5 * (1.0 - s_prev) + 0.67 * p_prev, 0.0, 1.2)
        brk_drive = np.clip((s_prev - 0.30) / 0.55, 0.0, 1.2)

        f_self = def_both * prev_state
        partner_prop_unmet = def_p[PARTNER_IDX] * ext_drive[PARTNER_IDX]
        partner_brk_unmet = def_s[PARTNER_IDX] * brk_drive[PARTNER_IDX]
        f_partner = np.stack(
            [partner_brk_unmet - 0.8 * partner_prop_unmet, partner_prop_unmet - 0.5 * partner_brk_unmet],
            axis=-1,
        )
        contra_prop = 0.5 * (
            def_p[CONTRA_0] * ext_drive[CONTRA_0] + def_p[CONTRA_1] * ext_drive[CONTRA_1]
        )
        f_contra_p = contra_prop[:, None] * (-role)
        contra_brk = 0.5 * (
            def_s[CONTRA_0] * brk_drive[CONTRA_0] + def_s[CONTRA_1] * brk_drive[CONTRA_1]
        )
        f_contra_s = contra_brk[:, None] * role

        features = [
            expand(g[0]) * direction,
            expand(g[4]) * direction,
            expand(g[6]) * role,
            expand(g[1]),
            loc[..., 1],
            loc[..., 2],
            loc[..., 3],
            loc[..., 4],
            side,
            role,
            loc[..., 0],
            expand(g[2]),
            expand(g[5]),
            expand(g[3]),
            prev_state,
            prev_state[:, ::-1],
            f_self,
            f_partner,
            f_contra_p,
            f_contra_s,
        ]
        x = np.stack(features, -1).astype(np.float32)
        h = np.tanh(x @ self.w["w1"].T + self.w["b1"])
        return (1.0 / (1.0 + np.exp(-(h @ self.w["w2"].T + self.w["b2"])))).squeeze(-1)

    def __call__(self, obs):
        g, local = obs[0][0], obs[1][0]
        es_raw, ep_raw = self.tracker.update_from_obs(obs)
        self.eta_s = es_raw.astype(np.float32)
        self.eta_p = ep_raw.astype(np.float32)

        if self.kind == "gru":
            x = np.concatenate([np.broadcast_to(g[None], (4, 7)), local, self.side], -1)
            gi = x @ self.w["wi"].T + self.w["bi"]
            gh = self.hidden @ self.w["wh"].T + self.w["bh"]
            ir, iz, inn = np.split(gi, 3, -1)
            hr, hz, hn = np.split(gh, 3, -1)
            reset = 1.0 / (1.0 + np.exp(-(ir + hr)))
            update = 1.0 / (1.0 + np.exp(-(iz + hz)))
            self.hidden = (1.0 - update) * np.tanh(inn + reset * hn) + update * self.hidden
            out = 1.0 / (1.0 + np.exp(-(self.hidden @ self.w["wo"].T + self.w["bo"])))
            self.state = out.astype(np.float32)
            self.tracker.record_command(obs, self.state)
            return self.state.copy()

        if self.kind == "cross_gru":
            q = local[:, 0:1]
            partner_q = q[PARTNER_IDX]
            partner_prev = self.state[PARTNER_IDX]
            contra_q = 0.5 * (q[CONTRA_0] + q[CONTRA_1])
            x = np.concatenate(
                [np.broadcast_to(g[None], (4, 7)), local, self.side, partner_q, partner_prev, contra_q], -1
            )
            gi = x @ self.w["wi"].T + self.w["bi"]
            gh = self.hidden @ self.w["wh"].T + self.w["bh"]
            ir, iz, inn = np.split(gi, 3, -1)
            hr, hz, hn = np.split(gh, 3, -1)
            reset = 1.0 / (1.0 + np.exp(-(ir + hr)))
            update = 1.0 / (1.0 + np.exp(-(iz + hz)))
            self.hidden = (1.0 - update) * np.tanh(inn + reset * hn) + update * self.hidden
            out = 1.0 / (1.0 + np.exp(-(self.hidden @ self.w["wo"].T + self.w["bo"])))
            self.state = out.astype(np.float32)
            self.tracker.record_command(obs, self.state)
            return self.state.copy()

        if self.kind == "ter":
            es, ep = self.eta_s.copy(), self.eta_p.copy()
            if self.intervention == "no_eta":
                es = np.ones(4, dtype=np.float32)
                ep = np.ones(4, dtype=np.float32)
            elif self.intervention == "scrambled_leg":
                es = es[[2, 3, 0, 1]]
                ep = ep[[2, 3, 0, 1]]

            out_full = self._forward_ter_features(g, local, self.state, es, ep)
            if self.intervention == "healthy_clamped":
                out_nom = self._forward_ter_features(
                    g, local, self.state_no_eta, np.ones(4, dtype=np.float32), np.ones(4, dtype=np.float32)
                )
                self.state_no_eta = out_nom.astype(np.float32)
                out = out_nom.copy()
                if self.fault_leg >= 0:
                    # Allow only the faulted leg to use the TER output; clamp all 3 healthy legs to no_eta output
                    out[self.fault_leg] = out_full[self.fault_leg]
                self.state = out.astype(np.float32)
            else:
                self.state = out_full.astype(np.float32)
            self.tracker.record_command(obs, self.state)
            return self.state.copy()

        # Standard InterfacePolicy kinds or functional_pooled
        side = np.broadcast_to(self.side, (4, 2))
        role = np.broadcast_to(self.role, (4, 2))
        expand = lambda a: np.broadcast_to(np.float32(a), (4, 2))
        loc = np.broadcast_to(local[:, None, :], (4, 2, 5))
        aligned = self.kind not in ("generic_state", "generic_memory")
        direction = -side * role if aligned else 1.0
        features = [
            expand(g[0]) * direction,
            expand(g[4]) * direction,
            expand(g[6]) * (role if aligned else 1.0),
            expand(g[1]),
            loc[..., 1],
            loc[..., 2],
            loc[..., 3],
            loc[..., 4],
            side,
            role,
            loc[..., 0],
            expand(g[2]),
            expand(g[5]),
            expand(g[3]),
        ]
        if self.kind not in ("functional_state", "generic_state"):
            features += [self.state, self.state[:, ::-1]]
        if self.kind == "functional_pooled":
            q_leg = loc[..., 0]
            features += [
                q_leg[PARTNER_IDX],
                self.state[PARTNER_IDX],
                0.5 * (q_leg[CONTRA_0] + q_leg[CONTRA_1]),
                0.5 * (self.state[CONTRA_0] + self.state[CONTRA_1]),
            ]
        x = np.stack(features, -1).astype(np.float32)
        h = np.tanh(x @ self.w["w1"].T + self.w["b1"])
        out = (1.0 / (1.0 + np.exp(-(h @ self.w["w2"].T + self.w["b2"])))).squeeze(-1)
        self.state = out.astype(np.float32)
        self.tracker.record_command(obs, self.state)
        return self.state.copy()


def make_e2_model(method, seeds, device="cpu"):
    kind = E2_METHODS[method][0]
    if kind == "gru":
        model = OrdinaryGRU(seeds)
    elif kind == "cross_gru":
        model = CrossLegGRU(seeds)
    elif kind == "functional_pooled":
        model = FunctionalPooledPolicy(seeds)
    elif kind == "ter":
        model = TERPolicy(seeds)
    else:
        model = InterfacePolicy(kind, seeds, 4)
    model.to(device)
    model.side = model.side.to(device)
    if hasattr(model, "role"):
        model.role = model.role.to(device)
    return model


def reset_e2_model(model, batch, device):
    model.batch = batch
    neutral = torch.tensor([1.0, 0.0], device=device)
    model.state = neutral.expand(model.nseeds, batch, 4, 2).clone()
    if model.kind in ("gru", "cross_gru"):
        model.hidden = torch.zeros(model.nseeds, batch, 4, 3, device=device)
    if model.kind == "ter":
        model.eta_s = torch.ones(model.nseeds, batch, 4, device=device)
        model.eta_p = torch.ones(model.nseeds, batch, 4, device=device)
