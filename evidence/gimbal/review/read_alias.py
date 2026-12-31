"""Exact behavioral alias test and short separators for the camera grammar."""
from functools import lru_cache
import numpy as np
if __package__:
    from .read_world import MUL,PROJ,fields,require,scalar,signal
else:
    from read_world import MUL,PROJ,fields,require,scalar,signal


def structure(s):
    p,f,c=fields(s)
    noncentral=np.any(MUL[p[:,None],p[None,:]]!=MUL[p[None,:],p[:,None]],axis=1)
    active=bool(noncentral.any())
    if s[0]<2 or not p.any():
        return 0,tuple(p)
    return 1,tuple(p),tuple(f*noncentral),tuple(c*int(active))


def invisible(s):
    """Return key IDs for which toggling one existing flag has no observable effect."""
    p=fields(s)[0]
    center=(MUL[p[:,None],p[None,:]]==MUL[p[None,:],p[:,None]]).all(axis=1)
    f=[i for i in range(1,13)if center[i]]if s[0]>=2 else []
    c=list(range(1,13))if center.all() and s[0]==3 else []
    return f,c


@lru_cache(None)
def orders(n):
    return (np.indices((12,)*n).reshape(n,-1).T+1)*9


def witness(a,b,exhaust=False):
    """Shortest clean scalar separator. Earlier sensor positions can all be zero."""
    same=structure(a)==structure(b)
    if same and not exhaust:
        return []
    for n in range(1,4):
        words=orders(n)
        ua=signal(a,words)[1][:,-1,0]
        ub=signal(b,words)[1][:,-1,0]
        diff=np.flatnonzero(ua!=ub)
        if len(diff):
            i=diff[0]
            w=words[i].tolist()
            w[-1]+=int(np.flatnonzero(PROJ[ua[i]]!=PROJ[ub[i]])[0])
            require(not same and scalar(a,w)[:-1]==scalar(b,w)[:-1])
            require(scalar(a,w)[-1]!=scalar(b,w)[-1])
            return w
    require(same,'no separator in three commands')
    return []


def ceiling(raw,truth,gain):
    """Best arbitrary mapping from signed features to the three target values."""
    f=np.asarray(raw).ravel()
    y=np.asarray(truth).ravel()
    require(f.shape==y.shape and len(y)>0)
    require(f.dtype.kind in 'iu' and y.dtype.kind in 'iu')
    require(max(abs(f).max(),abs(y).max())<=1)
    cnt=np.bincount(3*(f+1)+(y+1),minlength=9).reshape(3,3)
    error=abs(np.arange(3)[:,None]-np.arange(3)[None,:])*abs(gain)
    return float((cnt@np.maximum(0,1-error/2)).max(axis=1).sum()/len(y))
