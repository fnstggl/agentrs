"""Learn a distribution over complete alternative write traces."""
import ctypes as ct
from functools import lru_cache
import numpy as np
from . import binding as b,learn,proposals
from .records import CACHE,require

MODES=('live','repeated','scramble','blind')
WIDTH=48
SHAPE=(46,WIDTH)


@lru_cache(None)
def dll():
    z=ct.CDLL(str(CACHE/'integrate.so'))
    z.combine.argtypes=[ct.c_int]*3+[ct.c_void_p]*4
    z.combine.restype=None
    return z


def calculate(x,y,m):
    a,v=proposals.data(x,y)
    bank=proposals.offer(a,v,m)
    evidence=b.evidence(a,v,bank,m)
    loads=b.rounded(b.average(evidence))
    result=np.empty(bank.shape[:2])
    dll().combine(m,a.shape[1],len(a),a.ctypes.data,v.ctypes.data,bank.ctypes.data,result.ctypes.data)
    require(np.isfinite(result).all(),'integrated evidence')
    p=evidence[...,:4]
    extra=np.stack([result/10.,(result-result.max(axis=1,keepdims=True))/5.,
                    p.max(axis=-1).mean(-1),np.abs(loads).mean(-1)],axis=-1)
    return bank,loads,extra


def input_rows(bank,extra,blind=False):
    a=learn.features(bank[...,14:32],blind)
    x=np.zeros_like(extra) if blind else extra
    return np.concatenate([a,x,x-x.mean(-2,keepdims=True)],axis=-1),10*x[...,0]


def log_norm(x):
    z=x-x.max(axis=-1,keepdims=True)
    return z-np.log(np.exp(z).sum(-1,keepdims=True))


def start(group):
    state=np.zeros((len(MODES),3,*SHAPE),dtype='<f8')
    state[:,0,:45]=np.random.default_rng([315499,group]).normal(scale=.12,size=(45,WIDTH))
    return state


def forward(w,inputs):
    x,e=inputs
    z=np.tanh(x@w[:44]+w[44])
    return log_norm(e+z@w[45]),z


def objective(w,inputs,returns):
    logp,z=forward(w,inputs)
    post=logp+returns
    logq=log_norm(post)
    loss=float((logq-post).mean())
    r=(np.exp(logp)-np.exp(logq))/len(z)
    du=r[...,None]*(1-z*z)*w[45]
    grad=np.empty_like(w)
    grad[:44]=inputs[0].reshape(-1,44).T@du.reshape(-1,WIDTH)
    grad[44]=du.sum(axis=(0,1))
    grad[45]=r.ravel()@z.reshape(-1,WIDTH)
    return loss,grad


def update(state,j,inputs,u):
    w,m,v=state
    loss=0.
    for k in range(5):
        s=slice(20*k,20*k+20)
        value,g=objective(w,tuple(t[s] for t in inputs),u[s])
        loss+=value
        i=5*j+k+1
        m*=.9
        m+=.1*g
        v*=.999
        v+=.001*g*g
        w-=.003*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-8)
    require(np.isfinite(state).all(),'mixture update')
    return loss/5
