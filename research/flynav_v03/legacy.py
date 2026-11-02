"""Original v0.2 model/objective, with explicit solver status on small datasets."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from research.flynav_v01.v02_learning import preprocess, transform


def fit_spatial(q, markers, y, seed, config):
    # Same two filters, preprocessing, objective and prediction function as v0.2.
    # Small smoke data hit the inherited 800-iteration stop. Budget is now 3000;
    # a non-converged finite iterate is retained and labelled, never called converged.
    q,markers,y=np.asarray(q,float),np.asarray(markers,float),np.asarray(y,float)
    n,t,d=q.shape;k=config['learned_filters'];state=preprocess(q.reshape(-1,d))
    z=transform(state,q);marker_state=preprocess(markers);m=transform(marker_state,markers)
    hdim=2*k+m.shape[1];rng=np.random.default_rng(seed);l2=config['logistic_l2']
    initial=np.r_[rng.normal(0,.05,d*k),np.full(k,.1),rng.normal(0,.02,hdim),0.]
    def unpack(theta):
        return theta[:d*k].reshape(d,k),theta[d*k:d*k+k],theta[d*k+k:-1],theta[-1]
    def objective(theta):
        weights,bias,readout,intercept=unpack(theta)
        pre=z@weights+bias;h=np.maximum(pre,0)
        x=np.concatenate([h[:,-1],h.mean(1),m],1);logits=x@readout+intercept
        error=(expit(logits)-y)/n
        loss=np.mean(np.logaddexp(0,logits)-y*logits)+l2/2*(np.sum(weights**2)+readout@readout)
        dv=x.T@error+l2*readout
        dh=np.broadcast_to(error[:,None,None]*readout[k:2*k]/t,h.shape).copy()
        dh[:,-1]+=error[:,None]*readout[:k];dh*=pre>0
        dw=np.einsum('ntd,ntk->dk',z,dh)+l2*weights
        return loss,np.r_[dw.ravel(),dh.sum((0,1)),dv,error.sum()]
    result=minimize(objective,initial,jac=True,method='L-BFGS-B',
                    options=dict(maxiter=3000,ftol=1e-10,gtol=1e-6))
    weights,bias,readout,intercept=unpack(result.x)
    state.update(weights=weights,bias=bias,readout=readout,intercept=intercept,
                 marker_state=marker_state,parameters=len(result.x),iterations=result.nit,
                 converged=bool(result.success),solver_message=str(result.message))
    return state
