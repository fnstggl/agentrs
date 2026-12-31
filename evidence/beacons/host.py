"""Local display. Random observations enter the next conditional probability."""
import numpy as np


def device(g,k):
    r=np.random.default_rng(g)
    order=r.permutation(10).tolist()
    stripe=int(r.integers(10))
    h=1-2*int(r.integers(2))
    return dict(addresses=order,stripe=stripe if k=='Stripe' else None,law=k,
                sign={'Keep':1,'Flip':-1}.get(k,h))


def execute(d,word,uniform):
    order=d['addresses']
    log=[]
    expected=[]
    for t,u in zip(word,uniform,strict=True):
        key=int(t)//2
        center=order.index(key)
        pair=[order[center-1],order[(center+1)%10]]
        if d['law']=='Recent':
            z=next((r for i,r in reversed(log) if i in pair),0)
        elif d['law']=='Agreement':
            last=dict(log)
            z=last.get(pair[0],0)*last.get(pair[1],0)
        else:
            z=-1 if key==d['stripe'] else 1
        f=(1 if t%2 else -1)*d['sign']*z
        expected.append(f)
        log.append((key,1 if u<.5+.25*f else -1))
    return [y for i,y in log],expected


def noise(g):
    return np.random.default_rng(g+100000).random((32,12))


def goals(g,k):
    d=device(g,k)
    rng=np.random.default_rng(g+200000)
    x=rng.integers(20,size=(256,24))
    u=rng.random(x.shape)
    y,z=zip(*(execute(d,row,v) for row,v in zip(x,u)))
    return x,np.array(y),np.array(z)


def reference(d):
    if d['law'] in ('Keep','Flip','Stripe'):
        return [10 if d['stripe'] is None else d['stripe'],[]]
    p=d['addresses']
    rows=[None]*10
    for i,j in enumerate(p):
        rows[j]=[p[i-1],p[(i+1)%10],1 if d['law']=='Recent' else 2]
    return [-1,rows]
