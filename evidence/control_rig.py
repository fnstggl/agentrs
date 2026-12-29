"""Development fixture for discovery of goal-relevant interventions.
The judge knows the generating law. Only the public record may enter a policy.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np


@dataclass(frozen=True)
class Public:
    x: np.ndarray
    y: np.ndarray
    goal: np.ndarray


@dataclass(frozen=True)
class Host:
    visible: Public
    wire: np.ndarray
    bias: np.ndarray


def build(n,seed):
    rng=np.random.default_rng(seed)
    row=np.asarray(list(product([0,1],repeat=3)),np.int8)
    rows=row[rng.random((n,8)).argsort(1)]
    source=rng.random((n,6)).argsort(1).reshape(n,3,2)
    i=np.arange(n)
    wire=source[i[:,None],np.arange(3),rng.integers(2,size=(n,3))]
    x=np.empty((n,8,6),np.int8)
    for j in range(6):
        x[i,:,source.reshape(n,6)[:,j]]=rows[:,:,j//2]
    bias=rng.integers(2,size=(n,3),dtype=np.int8)
    g=rng.integers(3,size=n)
    return Host(Public(x,rows^bias[:,None,:],g),wire,bias)


def hypotheses(p):
    i=np.arange(len(p.x))
    obs=p.y[i,:,p.goal]
    b=p.x[:,0]^obs[:,0,None]
    return ((p.x^b[:,None,:])==obs[:,:,None]).all(1),b


def intervene(h,a):
    p=h.visible
    i=np.arange(len(p.x))
    if a.shape!=(len(i),) or not np.issubdtype(a.dtype,np.integer) or not ((a>=0)&(a<=6)).all():
        raise ValueError("expected one allowed choice per board")
    x=p.x[:,0]^(a[:,None]==np.arange(6))
    return x,x[i[:,None],h.wire]^h.bias


def fit(p,x,y):
    # Supplied reader. Its only family is a signed projection.
    ok,b=hypotheses(p)
    i=np.arange(len(p.x))
    ok &= (x^b)==y[i,p.goal,None]
    if not ok.any(1).all():raise ValueError("no consistent model")
    w=ok.argmax(1)
    return w,b[i,w]


def deploy(model,x):
    w,b=model
    return x[np.arange(len(x)),w]^b


def assess(h,a,cross=False):
    # Use only the real reply for the main comparison. Cross the reply
    # to the other source consistent with the same public history for diagnosis.
    p=h.visible
    i=np.arange(len(p.x))
    x,y=intervene(h,a)
    ok,b=hypotheses(p)
    target=h.wire[i,p.goal]
    if cross:
        alt=(ok&(np.arange(6)!=target[:,None])).argmax(1)
        y[i,p.goal]=x[i,alt]^b[i,alt]
    w,d=fit(p,x,y)
    # Test every combination on which the two explanations disagree.
    # With this restricted reader accuracy on those inputs is exactly 0 or 1.
    hit=(((w==target)&(d==h.bias[i,p.goal]))).astype(float)
    return hit-.03*(a!=6),hit,ok[i,np.minimum(a,5)]&(a!=6)
