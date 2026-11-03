"""Summarize saved temporal pilot; no training or new physics."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .identification import SLICES


def summarize(out):
    result=json.loads((out/'result.json').read_text(encoding='utf-8'))
    rows=result['physics']['rows']; lower=[]
    for row in rows:
        case,condition=row['case'],row['condition']
        with np.load(out/f'probe_{case}_{condition}.npz') as z, np.load(out/f'probe_{case}_nominal.npz') as n:
            matrix=z['truth'][:,:,2:].reshape(16,6)
            target=(n['truth'][:,:,0]*.01).ravel()
            raw=z['frames'][0,0,SLICES['raw']]
            solution=lsq_linear(matrix,target,bounds=(np.maximum(-raw[2:],-.02),np.minimum(1-raw[2:],.02)),tol=1e-12)
            item=dict(case=case,condition=condition,
                unregularized_bounded_model_residual=float(np.linalg.norm(matrix@solution.x-target)/np.linalg.norm(target)))
            lower.append(item)
    (out/'model_lower_bounds.json').write_text(json.dumps(lower,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    x=np.arange(len(rows));labels=[f"{r['case']}:{r['condition']}" for r in rows]
    for name,label in [('mix_prior_relative_error','Learned prior'),('mix_scalar_relative_error','Best scalar'),('mix_calibrated_relative_error','Paired calibration')]:
        axes[0].plot(x,[100*r[name] for r in rows],'-o',label=label)
    axes[0].set(title='New mixture response prediction',ylabel='Relative error (%)')
    for name,label in [('recruitment_relative_residual','64-step population'),('qp_relative_residual','Converged same-model QP')]:
        axes[1].plot(x,[100*r[name] for r in rows],'-o',label=label)
    axes[1].plot(x,[100*r['unregularized_bounded_model_residual'] for r in lower],'--',label='Unpenalized linear optimum')
    axes[1].set(title='Other-leg, four-window target',ylabel='Relative residual (%)')
    for ax in axes[:2]:
        ax.set_xticks(x,labels,rotation=40,ha='right');ax.legend(fontsize=8);ax.grid(alpha=.2)
    fit=result['fit'];h=[20,40,120,240]
    axes[2].plot(h,fit['development_rmse_by_horizon'],'-o',label='State-conditioned predictor')
    axes[2].plot(h,fit['static_mean_rmse_by_horizon'],'-o',label='Static mean')
    axes[2].set(title='Historical development only',xlabel='Horizon (ms)',ylabel='Effect RMSE (scaled m/s per activity)')
    axes[2].legend(fontsize=8);axes[2].grid(alpha=.2)
    fig.savefig(out/'mechanism_pilot.png',dpi=180);plt.close(fig)
    print(json.dumps(lower,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    summarize(parser.parse_args().output)
