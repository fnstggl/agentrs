"""Independent nuisance loads. Recode the output in the host only."""
import numpy as np
from . import host,port
from .records import FIRST,archive,digest,canonical,eligible,measure

START=FIRST+1000


def device(g,k):
    d=host.device(g,k)
    d['loads'][2:]=d['loads'][9:]+d['loads'][2:9]
    if d['stripe']>=2:
        d['stripe']=2+(d['stripe']-2+5)%12
    d['sign']=-host.device(g-1000,k)['sign']
    return d


def goals(g,k):
    d=device(g,k)
    r=np.random.default_rng(g+200000)
    x=r.integers(28,size=(256,24))
    y,z=zip(*(host.execute(d,w,a) for w,a in zip(x,r.random(x.shape))))
    return x,np.asarray(y),np.asarray(z)


def buy(g,k):
    d=device(g,k)
    x,y,seals=[],[],[]
    r=np.random.default_rng(130002)
    for i,u in enumerate(host.noise(g)[:16]):
        if i<2:
            w=port.OPEN[i].copy()
        else:
            w=(2*r.permutation(13)[:12]+2+r.integers(2,size=12)).tolist()
        port.order(w,i)
        seals.append(digest(canonical([x,y,w])))
        x.append(w)
        y.append(host.execute(d,w,u)[0])
    return dict(g=g,k=k,x=x,y=y,seals=seals,sha=digest(canonical([x,y])),
                moves=224,replies=192,fields=384)


def unit(g,k):
    v,c=measure(buy,g,k)
    return dict(v,cost=c,ok=eligible(c))


if __name__=='__main__':
    archive('buy-recipient',unit,start=START)
