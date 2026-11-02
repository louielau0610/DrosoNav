"""Fixed sparse topology with differentiable edge magnitudes and matched controls."""
import json
import numpy as np
import torch
from torch import nn


class SparseProduct(torch.autograd.Function):
    """CSR SpMM and sparse sampled derivative, with no dense trainable matrix."""

    @staticmethod
    def forward(ctx, values, state, topology):
        ctx.topology = topology
        ctx.save_for_backward(values, state)
        matrix = torch.sparse_csr_tensor(topology.crow, topology.col, values,
                                         size=(topology.n, topology.n))
        return torch.sparse.mm(matrix, state.T.contiguous()).T

    @staticmethod
    def backward(ctx, grad):
        topology = ctx.topology
        values, state = ctx.saved_tensors
        matrix_t = torch.sparse_csr_tensor(topology.tcrow, topology.tcol, values[topology.tperm],
                                           size=(topology.n, topology.n))
        grad_state = torch.sparse.mm(matrix_t, grad.T.contiguous()).T
        pattern = torch.sparse_csr_tensor(topology.crow, topology.col, topology.ones,
                                          size=(topology.n, topology.n))
        grad_values = torch.sparse.sampled_addmm(pattern, grad.T.contiguous(), state,
                                               beta=0).values()
        return grad_values, grad_state, None


class SparseRate(nn.Module):
    def __init__(self, graph, inputs, outputs, gain=1.5):
        super().__init__()
        self.n = len(graph['body_id'])
        pre, post, raw = graph['pre'], graph['post'], graph['raw_count']
        order = np.lexsort((pre, post))
        pre, post, raw = pre[order], post[order], raw[order]
        denominator = np.bincount(post, weights=raw, minlength=self.n)
        magnitude = gain * raw / denominator[post]
        self.register_buffer('base', torch.tensor(magnitude * graph['sign'][pre], dtype=torch.float32))
        self.register_buffer('crow', torch.tensor(np.r_[0,np.cumsum(np.bincount(post,minlength=self.n))]))
        self.register_buffer('col', torch.tensor(pre))
        tperm = np.lexsort((post, pre))
        self.register_buffer('tperm', torch.tensor(tperm))
        self.register_buffer('tcrow', torch.tensor(np.r_[0,np.cumsum(np.bincount(pre,minlength=self.n))]))
        self.register_buffer('tcol', torch.tensor(post[tperm]))
        self.register_buffer('ones', torch.ones(len(pre)))
        self.register_buffer('inputs', torch.tensor(inputs))
        self.register_buffer('outputs', torch.tensor(outputs))
        self.log_multiplier = nn.Parameter(torch.randn(len(pre)) * .1)
        self.bias = nn.Parameter(torch.zeros(self.n))
        self.head = nn.Linear(2, 2)

    def forward(self, x):
        h = x.new_zeros((len(x), self.n))
        values = self.base * self.log_multiplier.exp()
        for step in x.unbind(dim=1):
            drive = step.new_zeros((len(x), self.n))
            drive[:, self.inputs] = step
            rec = SparseProduct.apply(values, h, self)
            h = .5 * h + .5 * torch.tanh(rec + drive + self.bias)
        return self.head(h[:, self.outputs])


class Gated(nn.Module):
    def __init__(self, kind, input_size, target_params):
        super().__init__()
        gates = 3 if kind == 'GRU' else 4
        count = lambda h: gates * (h * input_size + h * h + 2 * h) + 2 * h + 2 + 6
        self.hidden_size = min(range(1, 1024), key=lambda h: abs(count(h)-target_params))
        self.recurrent = getattr(nn, kind)(input_size, self.hidden_size, batch_first=True)
        self.bottleneck = nn.Linear(self.hidden_size, 2)
        self.head = nn.Linear(2, 2)

    def forward(self, x):
        _, state = self.recurrent(x)
        h = state[0] if isinstance(state, tuple) else state
        return self.head(self.bottleneck(h[-1]))


class DirectFF(nn.Module):
    def __init__(self, graph, inputs, outputs):
        super().__init__()
        keep = np.isin(graph['pre'], inputs) & np.isin(graph['post'], outputs)
        pre, post, raw = graph['pre'][keep], graph['post'][keep], graph['raw_count'][keep]
        input_lookup = {int(v): i for i, v in enumerate(inputs)}
        output_lookup = {int(v): i for i, v in enumerate(outputs)}
        self.register_buffer('pre', torch.tensor([input_lookup[int(v)] for v in pre]))
        self.register_buffer('post', torch.tensor([output_lookup[int(v)] for v in post]))
        denominator = np.bincount(graph['post'], weights=graph['raw_count'], minlength=len(graph['body_id']))
        base = 1.5 * raw / denominator[post] * graph['sign'][pre]
        self.register_buffer('base', torch.tensor(base, dtype=torch.float32))
        self.log_multiplier = nn.Parameter(torch.randn(len(pre)) * .1)
        self.bias = nn.Parameter(torch.zeros(2))
        self.head = nn.Linear(2, 2)

    def forward(self, x):
        z = x.mean(dim=1)[:, self.pre] * (self.base * self.log_multiplier.exp())
        h = x.new_zeros((len(x), 2)).index_add(1, self.post, z)
        return self.head(torch.tanh(h + self.bias))


def make_model(out, name, seed, device):
    torch.manual_seed(seed)
    cat = json.loads((out / 'graph_catalog.json').read_text(encoding='utf-8'))
    graph_name = name if name.startswith('R') or name == 'O' else 'O'
    with np.load(out / f'graphs/{graph_name}.npz') as d:
        graph = {k: d[k] for k in d.files}
    target = len(graph['pre']) + len(graph['body_id']) + 6
    if name in ['GRU', 'LSTM']:
        model = Gated(name, len(cat['inputs']), target)
    elif name == 'FF':
        model = DirectFF(graph, cat['inputs'], cat['outputs'])
    else:
        model = SparseRate(graph, cat['inputs'], cat['outputs'])
    return model.to(device)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
