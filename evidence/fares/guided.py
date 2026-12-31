"""One learned proposal mechanism, ablations and stronger fresh rebuilding."""
from ctypes import CDLL,c_int,c_void_p
from functools import lru_cache
import sys
import numpy as np
import torch
from . import port,network,train,search,fit
from .records import (CACHE,FIRST,measure,total,canonical,digest,require,read,archive)


# examples, shuffled, reasoning steps, use in generation, ignore bill loss, wider
SETTINGS={
    'guide':(10000,False,2,True,False,False),
    'identity':(10000,False,2,True,False,False),
    'disabled':(10000,False,2,False,False,False),
    'shuffle':(10000,True,2,True,False,False),
    'zero':(0,False,2,True,False,False),
    'hundred':(100,False,2,True,False,False),
    'thousand':(1000,False,2,True,False,False),
    'local':(10000,False,0,True,False,False),
    'alone':(10000,False,2,True,True,False),
    'wider':(10000,False,2,True,False,True),
}
EXTRAS={'guide':'rank','disabled':'rerank','alone':'peak-guide'}


@lru_cache(None)
def library():
    q=CDLL(str(CACHE/'guide.so')).guided
    q.argtypes=[c_int]*5+[c_void_p]*6
    q.restype=None
    return q


@torch.inference_mode()
def propose(h,x,y,n,shuffle,steps):
    net,checkpoint=train.restore(h,shuffle,n)
    t=network.incidence(24,[x],[y])
    edge,clock=net(24,t,steps)
    u=edge[0].numpy()
    require(np.max(abs(u-u.T))<1e-5,'symmetry')
    vals=np.rint((u+u.T)*2048).astype('i4')
    pref=int(np.rint(clock.item()*4096))
    load=train.checkpoint(h,shuffle,n).stat().st_size
    w=dict(prior=checkpoint['sha'],examples=n,shuffled=shuffle,passes=steps,bytes=load,
           relations=t[0].shape[0],messages=steps*4*24**3,
           tensors=[digest(r.numpy().tobytes())for r in t],
           value=vals.astype('<i2').tobytes().hex(),timing=pref)
    return vals,pref,w


def draw(x,y,values,chains,steps,only,seed):
    a=np.ascontiguousarray(x,'u1')
    b=np.ascontiguousarray(np.abs(y),'u1')
    require(a.shape==(len(b),8) and b.shape==(len(a),) and 1<=len(a)<=32 and
            a.max()<96 and b.max()<=8 and values.shape==(24,24) and
            values.dtype==np.int32 and values.flags.c_contiguous and
            np.array_equal(values,values.T) and abs(values.astype(float)).max()<=4096 and
            1<=chains<=128 and 1<=steps<=4096,'native')
    labels=np.empty((2*chains,24),'u1')
    high=np.empty(2*chains,'i4')
    bill=np.zeros(4,'u8')
    library()(len(a),chains,steps,seed,int(only),
              *(q.ctypes.data for q in (a,b,values,labels,high,bill)))
    require(int(bill[0])==2*chains*steps and
            all(np.all((labels==j).sum(1)==6) for j in range(4)),'completeness')
    ix=np.stack([(labels==i).argmax(1)for i in range(4)],axis=1)
    bank=np.zeros((len(labels),26),'u1')
    bank[:,0]=np.repeat([2,3],chains)
    bank[:,2:]=np.take_along_axis(ix.argsort(1).argsort(1),labels,axis=1)
    loss=(search.simulate(bank,a)!=b).sum(1)
    u=affinity(bank,values)
    require(np.array_equal(high,u+(0 if only else 8192*(len(a)-loss))),'score parity')
    return bank,loss,bill.tolist()


def affinity(bank,values):
    i,j=np.triu_indices(24,1)
    return (bank[:,i+2]==bank[:,j+2])@values[i,j]


def hypotheses(h,x,y,config):
    port.check(x,y)
    n,shuffle,steps,guide,only,wide=config
    values,clock,w=propose(h,x,y,n,shuffle,steps)
    bank,t,j=search.simple_bank(x,y)
    stopped=100*int(t[j])<=16*len(y)
    chains,rounds,seed=(80,3072,74019) if wide else (48,1536,74018)
    bill=[0]*4
    rank=t.astype(float)
    raw=j
    if not stopped:
        used=values if guide else np.zeros_like(values)
        a,e,bill=draw(x,y,used,chains,rounds,only,seed)
        val=affinity(a,values)+clock*np.where(a[:,0]==3,1,-1)
        raw=24+int(val.argmax())
        # Center on the best candidate to leave simple alternatives available.
        rank=np.r_[rank,e+(val.max()-val)/8192]
        bank=np.vstack([bank,a])
        t=np.r_[t,e]
    meta=dict(w,stop=stopped,config=list(config),chains=chains,rounds=rounds,seed=seed,
              work=bill,proposals=bank.tobytes().hex(),errors=t.tolist(),
              ticks=int(np.size(x)*(len(bank)+(0 if only else bill[0]-bill[1]))),
              raw=raw)
    return bank,t,rank,meta


def score(bank,t,meta):
    idx,p=search.posterior(bank,t)
    return search.project(bank,idx,p,meta.copy())


def solve(h,x,y,m):
    a,t,r,w=hypotheses(h,x,y,SETTINGS[m])
    s,log=score(a,t,w)
    out={m:(s,log)}
    if m in ('guide','disabled'):
        out[EXTRAS[m]]=score(a,r,w)
    if m=='alone':
        out[EXTRAS[m]]=search.unpack(a[w['raw']]),w
    return out


def release(h,x,y):
    prefix=digest(canonical([x,y]))
    out={}
    for name in SETTINGS:
        v,c=measure(solve,h,x,y,name)
        for m,(s,w) in v.items():
            out[m]=fit.package(s,w,c,prefix)
    require(out['guide']['raw']==out['identity']['raw']and
            out['guide']['work']==out['identity']['work'],'determinism')
    return out


def unit(t):
    h=t['g']-FIRST
    return fit.unit(t,lambda x,y:release(h,x,y),'guide')


if __name__=='__main__':
    for name in sys.argv[1:]:
        a=read('buy-'+name)
        archive('guided-'+name,lambda g,k:unit(a[g,k]))
