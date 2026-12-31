"""Bounded job history. Compute probabilities before state changes."""
from collections import deque
import numpy as np


def device(g,k):
    rng=np.random.default_rng(g)
    v=[0,2]+[(-2,-1,1,2)[i] for i in rng.integers(4,size=12)]
    stripe=int(rng.integers(1,14))
    h=1-2*int(rng.integers(2))
    return dict(rule=k,loads=v,stripe=stripe if k=='Stripe' else 0,
                sign={'Keep':1,'Flip':-1}.get(k,h))


def execute(d,word,uniform):
    queue=deque(maxlen=3)
    observed=[]
    levels=[]
    for a,u in zip(word,uniform,strict=True):
        k,direction=divmod(int(a),2)
        sign=direction*2-1
        if d['rule'] in ('Hold','Undo'):
            z=sum(queue)+(queue[0] if queue else 0)
        else:
            z=-5 if k==d['stripe'] and k else 5
        value=d['sign']*sign*z
        levels.append(value)
        accepted=u<.5+value/20
        observed.append(1 if accepted else -1)
        if accepted:
            queue.appendleft(d['loads'][k]*sign)
        elif d['rule']=='Undo' and queue:
            queue.popleft()
    return observed,levels


def noise(g):
    return np.random.default_rng(g+100000).random((32,12))


def goals(g,k):
    d=device(g,k)
    r=np.random.default_rng(g+200000)
    x=r.integers(28,size=(256,24))
    u=r.random(x.shape)
    y,z=zip(*(execute(d,w,a) for w,a in zip(x,u)))
    return x,np.array(y),np.array(z)


def reference(d):
    k=d['rule']
    if k in ('Keep','Flip','Stripe'):
        return [d['stripe'],[],[],[]]
    return [-1,d['loads'],[[2,3,4] if k=='Hold' else [3,4,0],[1,2,3]],[2,1,1]]
