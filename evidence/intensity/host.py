"""Local two-axis simulator. No projection values leave the public port."""
import numpy as np
from .records import RULES,require
from .port import BASE


def device(g,k):
    require(k in RULES,'device')
    r=np.random.default_rng(g)
    w=r.integers(-8,9,(2,12)).tolist()
    d=r.choice(np.arange(1,5),2,replace=False).tolist()
    a,c=r.uniform(.65,1.35,2)
    b=r.uniform(-240,240)
    sign=1-2*int(r.integers(2))
    if k in ('Keep','Invert'):
        sign=1 if k=='Keep' else -1
        sp=BASE
    else:
        mode={'Rebind':[0,0],'Window':[1,1],'Motion':[2,3]}[k]
        sp=[[m,t if m else 0,v] for m,t,v in zip(mode,d,w)]
    return sp,sign*np.array([b,a,c])


def response(sp,h,words):
    x=np.asarray(words)
    val=np.full(x.shape,h[0],dtype=float)
    for j,(m,d,v) in enumerate(sp):
        now=sum(np.where(x==0,0,np.where((x-1)&(1<<i),a,-a))
                for i,a in enumerate(v))
        old=np.zeros_like(now)
        if d:
            old[:,d:]=now[:,:-d]
        if m==1:
            energy=now**2+old**2
        elif m==2:
            energy=(now-old)**2
        elif m==3:
            energy=(now+old)**2
        else:
            energy=now**2
        val+=h[j+1]*energy
    return val


def goals(g):
    r=np.random.default_rng(g+2000000)
    x=r.integers(1,4097,(128,16))
    z=r.random((64,15))
    for i,u in enumerate(z.T,1):
        x[64:,i]=np.where(u<.4,x[64:,i-1],np.where(u<.7,4097-x[64:,i-1],x[64:,i]))
    return x


def noise(g):
    return np.random.default_rng(g+1000000).normal(0,160,(32,8))
