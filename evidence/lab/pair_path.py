"""Construct a sparse predictor by projecting successive conditional forecasts.

The distance between score functions is their expected squared difference
under a public design. At each step choose an additional pair of terms,
jointly refitting all weights with respect to the current forecast. Permit
a different forecast at each depth. No outcome is consulted in projection.
"""
import numpy as np
from .graph import check


def construct(steps,gram,groups,pair=True):
    gram=np.asarray(gram,float)
    n=len(groups)
    check(gram.shape==(n,n) and np.allclose(gram,gram.T))
    current=[]
    history=[]
    residual=gram.copy()
    for teacher in steps:
        target=np.asarray(teacher,float)
        check(target.shape==(n,) and np.isfinite(target).all())
        viable=~np.isin(groups,groups[current])
        i=np.flatnonzero(viable)
        diag=np.diag(residual)
        c=residual@target
        if pair:
            i,j=np.nonzero(np.triu(viable[:,None]&viable[None,:]&(groups[:,None]!=groups[None,:]),1))
            denom=diag[i]*diag[j]-residual[i,j]**2
            check(len(i)>0 and denom.min()>1.e-9)
            gain=(diag[i]*c[j]**2+diag[j]*c[i]**2-2*residual[i,j]*c[i]*c[j])/denom
            pick=int(gain.argmax())
            add=[int(i[pick]),int(j[pick])]
        else:
            check(len(i)>0 and diag[i].min()>1.e-9)
            gain=c[i]**2/diag[i]
            pick=int(gain.argmax())
            add=[int(i[pick])]
        solo=c[add]**2/diag[add]
        current+=add
        cols=gram[current]
        ab=np.linalg.solve(cols[:,current],cols)
        weights=ab@target
        residual=gram-cols.T@ab
        history.append(dict(terms=current.copy(),weights=weights.tolist(),
            options=len(gain),gain=float(gain[pick]),individual=solo.tolist(),
            loss=float(target@residual@target)))
    return history
