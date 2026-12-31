"""Measure joint survival. Never inspect the hidden graph to assign credit."""
import numpy as np
from .effects import draw_pairs,evidence,offers
from .practice import support,draw,signals
from .records import require
from intensity.train import signature


def thin(g,start,d,h,ask):
    size=len(h)
    rng=np.random.default_rng([312195,g,start])
    order=rng.random((size,4,2*d)).argsort(-1)
    a=np.full((size,4,2),(1<<d)-1)
    def probe(u):
        x=u.reshape(size,1,8)
        y=ask(x)
        return (y^h)[:,0,1::2].astype(bool)
    require(probe(a).all(),'full word')
    for pos in order.transpose(2,0,1):
        m=1<<(pos%d)
        drop=np.stack([m*(pos>=d),m*(pos<d)],axis=2)
        z=a^drop
        keep=probe(z)
        a=np.where(keep[:,:,None],z,a)
    return a


def credit(a,d,i,j):
    t=((a[:,:,::-1,None]>>np.arange(d))&1).reshape(len(a),4,2*d)
    rows=np.arange(len(a))[:,None]
    cross=(t.transpose(0,2,1)@t)[rows,i,j]
    return (np.zeros((len(a),1)),6*t.mean(1),36*cross/4)


def settle(g,start,size,d,i,j,h):
    device=draw(g,start,size)
    purchases=[]
    def ask(x):
        y=signals(device,x)
        purchases.extend([x,y])
        return y
    a=thin(g,start,d,h,ask)
    t=credit(a,d,i,j)
    return t,signature(*purchases),signature(a,*t),a.tolist()


def context(g,start,size):
    x,y,d=support(g,start,size)
    i,j=draw_pairs(g,start,size,d)
    f=offers(evidence(x,y,d),i,j)
    return f,signature(x,y),signature(i,j,*f),d,i,j,y[:,:1,:1]
