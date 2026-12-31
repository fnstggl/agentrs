"""A shared predictor over ordered pairs, trained on fresh public consequences."""
import math
import ctypes as ct
from functools import lru_cache
import numpy as np
from .records import CACHE,require


@lru_cache(None)
def native():
    fn=ct.CDLL(str(CACHE/'features.so')).describe
    fn.argtypes=[ct.c_int]*5+[ct.c_void_p]*4
    fn.restype=ct.c_int
    return fn


def features(x,y,ab,keys):
    x,y,ab=[np.ascontiguousarray(a,dtype=np.int32) for a in (x,y,ab)]
    b,n,l=x.shape
    require(x.shape==y.shape and x.min()>=0 and x.max()<keys and y.min()>=0 and y.max()<=1
            and ab.shape==(b,ab.shape[1],2),'shape')
    out=np.empty((b,ab.shape[1],80))
    rc=native()(b,n,l,keys,ab.shape[1],x.ctypes.data,y.ctypes.data,ab.ctypes.data,out.ctypes.data)
    require(rc==0,'features')
    return out


def counts(n,t):
    # Distribution of the number of reports after n independent flips.
    right=np.array([math.comb(t,k)*.9**k*.1**(t-k) for k in range(t+1)])
    wrong=np.array([math.comb(n-t,k)*.1**k*.9**(n-t-k) for k in range(n-t+1)])
    return np.convolve(right,wrong)


def likelihood(y,reports):
    # A clean opposite pair makes the second request conflict. Promotion
    # during that conflict makes the immediate return conflict as well.
    q=reports.reshape(len(y),-1,23,3)
    h=(y[:,:2].mean((1,2))>.5).astype(np.uint8)
    q=q^h[:,None,None,None]
    second=q[:,:,:,1].sum(2)
    third=q[:,:,:5,2].sum(2)
    new=q[:,:,5:,2].sum(2)
    weights=[]
    for opposite,repaired,extra in [(0,0,2),(0,0,3),(1,0,0),(1,1,0)]:
        weights.append(counts(23,23*opposite)[second]*counts(5,5*repaired)[third]*
                       counts(18,extra)[new])
    return np.stack(weights,axis=2)


def initialize(seed):
    r=np.random.default_rng([6440,seed])
    def layer(d,h):
        return [r.normal(0,1./d**.5,size=(d,h)),np.zeros(h)]
    return [*layer(80,48),*layer(48,24),*layer(24,4)]


def forward(x,theta):
    a,b,c,d,e,f=theta
    t=np.tanh(x@a+b)
    u=np.tanh(t@c+d)
    z=u@e+f
    probs=np.exp(z-z.max(axis=1,keepdims=True))
    return t,u,probs/probs.sum(axis=1,keepdims=True)


def lossgrad(x,w,theta):
    t,u,p=forward(x,theta)
    mass=(p*w).sum(1,keepdims=True)
    loss=-float(np.log(mass).mean())
    dz=(p-p*w/mass)/len(x)
    du=(dz@theta[4].T)*(1-u*u)
    dt=(du@theta[2].T)*(1-t*t)
    return loss,[x.T@dt,dt.sum(0),t.T@du,du.sum(0),u.T@dz,dz.sum(0)]


def start(seed):
    p=initialize(seed)
    return [p,[np.zeros_like(v) for v in p],[np.zeros_like(v) for v in p]]


def update(x,w,state,step):
    par,first,second=state
    value,grad=lossgrad(x,w,par)
    for j,g in enumerate(grad):
        first[j]*=.9
        first[j]+=.1*g
        second[j]*=.999
        second[j]+=.001*g*g
        par[j]-=.003*(first[j]/(1-.9**step))/(np.sqrt(second[j]/(1-.999**step))+1.e-8)
    return value
