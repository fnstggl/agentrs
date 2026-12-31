"""One commitment for each complete six-part stack. Repeat on the same tape."""
import sys
import numpy as np
from . import port,host
from .records import archive,measure,digest,canonical,eligible,require,DESIGNS,FIRST


def edges():
    return [[10*i+8,4,10*i,4,10*i+8,6]for i in range(1,12)]


def spanning():
    pairs=[(1,1),(1,9),(9,1),(1,10),(10,1),(1,11),(11,1)]
    return [[10,j*10+4,18,8,l*10+4,m*10]for j,(l,m) in enumerate(pairs,2)]


def schedule(index,name):
    seed=[126508,DESIGNS.index(name),index]
    r=np.random.default_rng(seed)
    w=[v.copy()for v in port.OPEN]
    if name=='gauge':
        w+=edges()+spanning()
    while len(w)<32:
        if name=='plain':
            w.append(r.integers(120,size=6).tolist())
        else:
            require(name in ('cover','gauge'),'schedule')
            if name=='cover':
                positions=[0,2,4,3,2,1]
                if len(w)%2:
                    positions=positions[::-1]
                ids=r.choice(np.arange(1,12),6,replace=False)
            else:
                positions=[0,1,2,3,4,3]
                ids=r.permutation(11)[:6]+1
            w.append((10*ids+2*np.array(positions)+r.integers(2,size=6)).tolist())
    return w,seed


def forecast(w,offset):
    h=[0]*7
    ans=[]
    for a in w:
        j=(a%10)//2
        p=max(h[j:j+3])+4
        h[j:j+3]=[p]*3
        ans.append(p+offset)
    return ans


def fixed(index,name,ask):
    x,stream=schedule(index,name)
    y,events=[],[]
    for w in x:
        events.append(forecast(w,y[0][0]-4 if y else 0))
        y.append(ask(w))
    return dict(x=x,y=y,events=events,stream=stream)


def collect(index,name,reply):
    x,y,seals=[],[],[]
    def ask(w):
        j=len(x)
        port.order(j,w)
        seals.append(digest(canonical([x,y,w])))
        x.append(w.copy())
        a=reply(w.copy(),j)
        y.append(a.copy())
        return a
    if name=='bridge':
        from .review.profile_limit import buyer
        result=buyer(ask)
    elif name=='rival':
        from .review.rival import buyer
        result=buyer(ask)
    elif name=='active':
        from .active import buyer
        result=buyer(ask)
    else:
        result=fixed(index,name,ask)
    port.check(x,y)
    require(len(x)==32 and x==result['x'] and y==result['y'],'caller')
    return dict(result,sha=digest(canonical([x,y])),seals=seals,moves=256,resets=32,
                placements=192,reads=32,fields=576,replies=192)


def unit(g,k,name):
    d=host.device(g,k)
    t,b=measure(collect,g-FIRST,name,lambda w,j:host.answer(d,w))
    def old(w,j):
        require(t['x'][j]==w,'replay diverged')
        return t['y'][j]
    z,c=measure(collect,g-FIRST,name,old)
    require(canonical(t)==canonical(z),'repeatability')
    return dict(t,g=g,k=k,cost=b,replay=c,extra_moves=0,ok=eligible(b))


if __name__=='__main__':
    for name in sys.argv[1:]:
        archive('buy-'+name,lambda g,k:unit(g,k,name))
