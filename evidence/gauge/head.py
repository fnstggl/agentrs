"""Fresh restricted affine calibration. No inputs except graph values and measured bits."""
import numpy as np
from .records import require

GRID=np.array([(a,b) for a in (40,50,60) for b in (34,-34)],dtype=np.float64)/100


def fit(z,y):
    y=np.asarray(y)
    require(y.shape==z.shape and np.isin(y,[0,1]).all() and np.max(np.abs(z))<=32,'training')
    p=GRID[:,0,None]+GRID[:,1,None]*z.ravel()/32
    ll=np.log(np.where(y.ravel(),p,1-p)).sum(1)
    weight=np.exp(ll-ll.max())
    weight/=weight.sum()
    return dict(head=(weight@GRID).tolist(),weights=weight.tolist(),ll=ll.tolist())


def apply(head,z):
    p=head[0]+head[1]*z/32
    require(p.min()>=.05999 and p.max()<=.94001,'display range')
    return p
