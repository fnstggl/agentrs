"""The binding learner receives public observations and future paid forecast errors."""
import ctypes as ct
from functools import lru_cache
import numpy as np
from . import proposals
from .records import CACHE,require

WIDTH=24
SHAPE=(10,WIDTH)
CHOICES=np.array([-2.,-1.,1.,2.])
MODES=('live','repeated','exchange')


@lru_cache(None)
def library():
    z=ct.CDLL(str(CACHE/'binding.so'))
    p=ct.c_void_p
    z.evidence.argtypes=[ct.c_int]*3+[p]*4
    z.design.argtypes=[ct.c_int]+[p]*3
    z.evidence.restype=z.design.restype=None
    return z


def evidence(x,y,bank,m):
    a,b=proposals.data(x,y)
    count={2:6,3:18}[m]
    require(bank.dtype==np.float64 and bank.flags.c_contiguous and
            bank.shape==(len(a),count,33) and (abs(bank[:,:,:14])<=2).all(),'reference')
    out=np.empty((len(a),count,13,8))
    library().evidence(m,a.shape[1],len(a),a.ctypes.data,b.ctypes.data,
                       bank.ctypes.data,out.ctypes.data)
    require(np.isfinite(out).all(),'binding evidence')
    return out


def design(x,y):
    a,b=proposals.data(x,y)
    require(a.shape[1]==8,'practice only')
    out=np.zeros((len(a),6,96,13))
    library().design(len(a),a.ctypes.data,b.ctypes.data,out.ctypes.data)
    return out


def start(group):
    state=np.zeros((len(MODES),3,*SHAPE),dtype='<f8')
    state[:,0,:9]=np.random.default_rng([194306,group]).normal(scale=.35,size=(9,WIDTH))
    return state


def flip(a):
    b=a.copy()
    b[...,:4]=a[...,3::-1]
    b[...,4]=-a[...,4]
    return b


def average(a):
    return (2*(a[...,3]-a[...,0])+(a[...,2]-a[...,1]))


def middle(a):
    c=a[...,:4].cumsum(-1)
    return np.where(np.abs(average(a))<1.e-13,0,CHOICES[(c>=.5).argmax(-1)])


def forward(w,x):
    u,v=x,flip(x)
    p=np.tanh(u@w[:8]+w[8])
    q=np.tanh(v@w[:8]+w[8])
    a=average(u)*.5
    z=np.tanh(.5*((p-q)@w[9]))
    # tanh(atanh(a)+offset), including saturated posterior means.
    h=(a+z)/(1+a*z)
    return 2*h,(u,v,p,q,h)


def objective(w,x,d,y):
    gains,(u,v,p,q,h)=forward(w,x)
    f=(d@gains[...,None])[...,0]
    value=-np.log1p(y*f*.1).mean()
    df=-y/((10.+y*f)*f.size)
    r=(d.swapaxes(-2,-1)@df[...,None])[...,0]*(1-h*h)
    g=np.zeros_like(w)
    for sign,a,t in [(1.,u,p),(-1.,v,q)]:
        da=(sign*r)[...,None]*(1-t*t)*w[9]
        g[:8]+=a.reshape(-1,8).T@da.reshape(-1,WIDTH)
        g[8]+=da.reshape(-1,WIDTH).sum(0)
        g[9]+=(sign*r).ravel()@t.reshape(-1,WIDTH)
    return float(value),g


def step(state,block,x,d,y):
    w,m,v=state
    cost=0.
    for k in range(4):
        batch=slice(k*25,k*25+25)
        loss,g=objective(w,x[batch],d[batch],y[batch])
        cost+=loss
        i=block*4+k+1
        m*=.9
        m+=.1*g
        v*=.999
        v+=.001*g*g
        w-=.004*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-8)
    require(np.isfinite(state).all(),'update')
    return cost/4


def rounded(v):
    require(np.isfinite(v).all() and np.max(abs(v))<=2.0000001,'estimate')
    return np.concatenate([np.zeros((*v.shape[:-1],1),dtype=int),
                           (np.sign(v)*np.floor(abs(v)+.5)).astype(int)],axis=-1)
