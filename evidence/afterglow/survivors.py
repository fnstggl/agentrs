"""Retain intermediate executable hypotheses, with the incumbent in slot zero."""
from ctypes import CDLL,c_int,c_void_p
from functools import lru_cache
import numpy as np
from . import editor,credit as c,search
from .records import CACHE,require,digest


@lru_cache
def native():
    lib=CDLL(str(CACHE/'snapshots.so'))
    lib.trajectories.argtypes=[c_int]+[c_void_p]*3+[c_int]*3+[c_void_p]*5
    lib.trajectories.restype=None
    lib.snapshots.argtypes=[c_void_p,c_int,c_int]+[c_void_p]*3
    lib.snapshots.restype=None
    return lib


@lru_cache
def operations(mode,local):
    t=c.EDITS[c.EDITS[:,2]<(5 if mode==3 else 2)]
    return np.concatenate([np.column_stack([np.full(len(t),p),t])
                           for p in range(1 if local else 8)]).astype('i4')


def recover(a,x,y,preference=None):
    # Training always uses one preset with uniform proposals.
    local=preference is None
    paths,length=(4,200) if local else (12,1600)
    a=np.ascontiguousarray(a,dtype='i4')
    x,y=np.ascontiguousarray(x,dtype='i4'),np.ascontiguousarray(y,dtype='f8')
    require(a.shape==(86,) and a[0] in (2,3) and x.shape==y.shape and x.ndim==2
            and x.shape[1]==6 and 1<=len(x)<=32 and x.min()>=0 and x.max()<(1024 if local else 8192)
            and np.isfinite(y).all(),'recovery')
    search.unpack(a)
    actions=operations(int(a[0]),local)
    pref=np.zeros(len(actions)) if local else np.ascontiguousarray(preference,dtype='f8')
    require(pref.shape==(len(actions),) and np.isfinite(pref).all(),'weights')
    bank=np.empty((paths*9+1,86),np.int32)
    trace=np.empty((paths,length),np.int32)
    log=np.empty((paths,5))
    native().trajectories(len(x),x.ctypes.data,y.ctypes.data,a.ctypes.data,paths,length,
                          len(actions),actions.ctypes.data,pref.ctypes.data,
                          bank.ctypes.data,trace.ctypes.data,log.ctypes.data)
    native().snapshots(a.ctypes.data,paths,length,actions.ctypes.data,trace.ctypes.data,
                       bank[paths:].ctypes.data)
    bank[-1]=a
    j=int(log[:,0].argmin())
    bank[[0,j]]=bank[[j,0]]
    keep=np.zeros(len(bank),bool)
    keep[np.unique(bank,axis=0,return_index=True)[1]]=True
    return bank,keep,trace,log


def energies(z,y):
    v=y.reshape(len(y),1,-1)
    n=z.shape[2]+.35
    d=z.sum(2)
    xx=(z*z).sum(2)-d*d/n
    xy=(z*v).sum(2)-d*v.sum(2)/n
    gain=np.clip(abs(xy)/np.maximum(xx,1.e-10),.85,1.15)
    return (v*v).sum(2)-v.sum(2)**2/n+gain*(gain*xx-2*abs(xy))


def describe(bank,keep,x,y,future):
    z=c.simulate(bank,x)
    g,b=c.heads(z,y)
    e=z*g+b-y.reshape(len(y),1,-1)
    forecast=c.simulate(bank,future)*g+b
    # Mean disagreement under a uniform bank and two soft evidence weights.
    distance=np.minimum(abs(forecast[:,:,None,:]-forecast[:,None,:,:]),8).mean(3)/8
    score=energies(z,y)
    shift=score-score[:,:1]
    risks=[]
    for temp in (np.inf,1.28,5.):
        w=np.where(keep,np.exp(np.minimum(0.,-(score-np.min(score,axis=1,keepdims=True))/temp)),0.)
        w/=w.sum(1,keepdims=True)
        risks.append((distance*w[:,None,:]).sum(2))
    trail=bank[:,:,0]==3
    loss=np.mean(e**2,axis=2)
    forecast_gap=distance[:,:,0]
    different=bank!=bank[:,:1]
    dz=z-z[:,:1]
    fields=[np.log1p(abs(shift))*np.sign(shift),np.tanh(shift/4),np.log1p(loss),
            c.errors(e).mean(2),np.abs(e).max(2)/8,abs(g[:,:,0]),b[:,:,0]/4,
            np.mean(abs(dz),axis=2),np.mean(dz!=0,axis=2),forecast_gap,
            different[:,:,1:81].sum(2)/5,different[:,:,81:].sum(2)/3,*risks]
    base=np.stack(fields,axis=2)
    relative=base-base[:,:1]
    contexts=[trail,np.log1p(loss[:,:1]),np.log(keep.sum(1,keepdims=True)),
              np.minimum(2.,forecast_gap*10),np.exp(-np.maximum(0.,shift)/5.)]
    features=np.concatenate([relative]+[relative*v[:,:,None] for v in contexts],axis=2)
    return features,forecast,risks,score


def predict(f,params,keep):
    x,_,risks,_=f
    q=x@params
    allscores=dict(learning=q[:,:,0],exchange=q[:,:,1],unweighted=-risks[0],
                   medoid=-risks[1],soft=-risks[2])
    return {k:np.where(keep,np.round(v,12),-1.e10).argmax(1) for k,v in allscores.items()}


def parameters(stats):
    return np.linalg.solve(stats[:,:-2]+3.*np.eye(len(stats)),stats[:,-2:])
