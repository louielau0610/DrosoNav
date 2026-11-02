"""Measure fixed CUDA replay against eager sparse derivatives; no scientific training."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from learnable_data import load_data, write_json
from learnable_models import make_model

out=Path(sys.argv[1]).resolve()
torch.set_num_threads(2)
x,y,_=load_data(out,'train')
x=torch.tensor(x[:32],device='cuda'); y=torch.tensor(y[:32],device='cuda')
model=make_model(out,'O',991,'cuda')
reference=make_model(out,'O',991,'cuda')
model=torch.cuda.make_graphed_callables(model,(x,))
actual=model(x)
expected=reference(x)
probe=torch.tensor([[.3,-.7]],device='cuda').expand_as(actual)
actual.backward(probe)
expected.backward(probe)
output_error=float((actual-expected).abs().max())
gradient_error=max(float((p.grad-q.grad).abs().max()) for p,q in zip(model.parameters(),reference.parameters()))
assert torch.allclose(actual,expected,rtol=1e-5,atol=1e-6)
assert all(torch.allclose(p.grad,q.grad,rtol=1e-4,atol=1e-6) for p,q in zip(model.parameters(),reference.parameters()))
times={}
for key,m in [('eager',reference),('cuda_replay',model)]:
    torch.cuda.synchronize(); start=time.perf_counter()
    for _ in range(5):
        m.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(m(x),y)
        loss.backward()
    torch.cuda.synchronize()
    times[key]=(time.perf_counter()-start)/5
write_json(out/'cuda_replay_profile.json',dict(scientific_use=False,forward_max_abs=output_error,
            gradient_max_abs=gradient_error,seconds_per_forward_backward=times))
print('CUDA replay profile',times,'errors',output_error,gradient_error,flush=True)
