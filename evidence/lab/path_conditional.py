"""Compress conditional response hypotheses without changing neural parameters."""
import numpy as np

from .path_memory import STATIC
from .path_baseline import fit_sparse,admissible,vector
from .path_search import public


def compress(x,y,p,method='conditional'):
    if admissible(x,y)=='static':
        return [(STATIC,1.)]
    ids=np.arange(468) if p[:468].sum()>=.5 else np.arange(468,STATIC)
    if method=='measured':
        return fit_sparse(x,y,ids,scale=True,reg=.000001)
    mass=p[ids] if method!='uniform' else np.ones(len(ids))
    v=mass/mass.sum()
    a=public()
    z=np.vstack([4*x,a])
    b=np.r_[4*y,a[:,ids]@v]
    start=fit_sparse(z,b,ids,scale=True,reg=.00001)
    if method!='exchange':
        return start
    # Each substitution first preserves the existing coefficient. Refit
    # the selected support and stop when it fails to reduce residual loss.
    bank=z[:,ids]
    norm=(bank*bank).sum(0)
    for _ in range(3):
        w=vector(start)
        residual=z@w-b
        old=float(residual@residual)
        active=[i for i,_ in start]
        err=residual[:,None]-z[:,active]*w[active]
        loss=(err*err).sum(0)[:,None]+2*(err.T@bank)*w[active,None]+w[active,None]**2*norm
        loss[:,np.isin(ids,active)]=np.inf
        i,j=np.unravel_index(loss.argmin(),loss.shape)
        if loss[i,j]>=old:
            break
        active[i]=int(ids[j])
        candidate=fit_sparse(z,b,np.array(active),scale=True,reg=.00001)
        if float(np.square(z@vector(candidate)-b).sum())>=old:
            break
        start=candidate
    return start
