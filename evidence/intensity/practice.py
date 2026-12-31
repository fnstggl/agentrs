"""Single-path black box. Only the requested settings and replies leave this file."""
import numpy as np
from .port import OPEN,sensors
from .inverse import ATOM


def installation(g,i):
    a=np.random.default_rng([816117,g,i])
    m,t=ATOM[int(a.integers(13))]
    w=a.integers(-8,9,12)
    gain=a.uniform(.65,1.35)
    b=a.uniform(-240,240)
    flip=1-2*a.integers(2)
    # Actions have their own stream. Changing the device cannot change a setting.
    r=np.random.default_rng([816118,g,i])
    word=r.integers(1,4097,(32,8))
    word[:2]=OPEN
    for j,u in enumerate(r.random((7,8)),1):
        p=word[24:,j-1]
        word[24:,j]=np.where(u<.4,p,np.where(u<.7,4097-p,word[24:,j]))
    x=sensors(word)
    p=x@w
    q=np.zeros_like(p)
    if t:
        q[:,t:]=p[:,:-t]
    y=(p*p,p*p+q*q,(p-q)**2,(p+q)**2)[m]
    return x,flip*(b+gain*y)+a.normal(0,160,(32,8))


def buy(g,start,size):
    return tuple(np.stack(v) for v in zip(*(installation(g,start+i) for i in range(size))))
