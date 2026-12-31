"""Conventional constrained regressions over the 120 one-route assignments."""
from itertools import permutations
from functools import lru_cache
import numpy as np
if __package__:
    from .read_world import require,signal
else:
    from read_world import require,signal


PERMS=np.array(list(permutations(range(5))))


@lru_cache
def table():
    # Static behavior depends only on the drive and region.
    codes=np.arange(1024)
    bit=((codes[:,None]>>(PERMS[:,None,:]+5))&1)
    measured=((codes[:,None]>>np.arange(5))&1)
    return (bit*measured).sum(axis=2)*8


def losses(features,y):
    y=np.asarray(y,dtype='f8').ravel()
    x=np.asarray(features,dtype='f8').reshape(-1,len(y))
    # Minimize over intercept, then project the free slope onto the
    # two permitted closed intervals. The bias penalty acts as a
    # fractional 0.35 observation at zero predictor and zero response.
    xbar=x.sum(1)/(len(y)+.35)
    ybar=y.sum()/(len(y)+.35)
    xx=((x-xbar[:,None])**2).sum(1)+.35*xbar*xbar
    xy=((x-xbar[:,None])*(y-ybar)).sum(1)+.35*xbar*ybar
    require(min(xx)>0)
    slopes=np.copysign(np.clip(abs(xy/xx),.85,1.15),xy)
    biases=ybar-slopes*xbar
    costs=((x*slopes[:,None]+biases[:,None]-y)**2).sum(1)+.35*biases*biases
    return costs,slopes,biases


def static(x,y):
    X=table()[:,np.asarray(x)%1024]
    costs=losses(X,y)[0]
    indices=np.flatnonzero(costs<=costs.min()+1e-10)
    i=int(indices[0])
    return float(costs[i]),i,len(indices)


def check_logs(x,y,work,optimum=None):
    score,index,ties=static(x,y) if optimum is None else optimum
    logs=work['logs']
    best,j,visited,changed,sim=logs[0]
    require(abs(best-score)<1e-7 and j==index,'static choice')
    n=len(x)
    require((visited,changed,sim)==(120,0,120*n))
    require(len(logs)==(1 if score<1.75*6*n else 1+2*work['chains']),'cutoff')
    for value,start,size,accepted,orders in logs[1:]:
        require(size==work['steps']+1 and 0<=start<size and 0<=accepted<size and 0<=orders<=size*n)
    require(sum(v[2]for v in logs)==work['evaluations'] and sum(v[4]for v in logs)==work['orders'])
    return index,ties


def assignment(s):
    require(s[0] in (0,1))
    return 0 if not s[0] else int(np.flatnonzero((PERMS==s[1][0]).all(1))[0])
