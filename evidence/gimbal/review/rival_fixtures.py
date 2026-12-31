"""Disjoint simulation and exact behavioral comparisons."""
from collections import deque
from itertools import permutations, product
import json
import random
import resource
import sys
import time

import numpy as np
if __package__:
    from . import rival
else:
    import rival


def catalog():
    matrices=[]
    for p in permutations(range(3)):
        for s in product((1,-1),repeat=3):
            m=np.eye(3,dtype=np.int32)[list(p)].T*np.array(s)
            if round(np.linalg.det(m))==1:
                matrices.append(m)
    return matrices


M=catalog()
INDEX={tuple(m.flat):j for j,m in enumerate(M)}
MULTIPLY=[[INDEX[tuple((a@b).flat)] for b in M] for a in M]


def update(model,state,k):
    mode,p,f,c=model
    u,t=state
    if not k:
        return state
    a=p[k-1] if mode else k
    if mode<2:
        return a,0
    q=MULTIPLY[a][u] if f[k-1]^t else MULTIPLY[u][a]
    return q,t^c[k-1] if mode==3 else t


def witness(one,two):
    """A shortest distinguishing sequence, or None after product closure."""
    origin=(0,0)
    seen={(origin,origin)}
    queue=deque([(origin,origin,[])])
    while queue:
        l,r,w=queue.popleft()
        for k in range(1,13):
            a,b=update(one,l,k),update(two,r,k)
            if a[0]!=b[0]:
                c=int(np.flatnonzero(M[a[0]]!=M[b[0]])[0])
                return w+[9*k+c]
            if (a,b) not in seen:
                seen.add((a,b))
                queue.append((a,b,w+[9*k]))
    return None


def render(model,word):
    s=(0,0)
    z=[]
    for token in word:
        k,slot=divmod(token,9)
        s=update(model,s,k)
        z.append(int(M[s[0]].flat[slot]))
    return z


def sample(seed,kind):
    r=random.Random(seed)
    p=r.choices(range(24),k=12)
    f=r.choices((0,1),k=12)
    c=r.choices((0,1),k=12)
    a=r.uniform(.9,1.1)*r.choice((-1,1))
    b=r.uniform(-.3,.3)
    if kind==0:
        return [0,[],[],[]],1-2*(seed%2),0.
    return [kind,p,f if kind>=2 else [],c if kind==3 else []],a,b


def acquire(seed,m,rule):
    truth,g,b=sample(seed,m)
    r=random.Random(seed+236877)
    q=random.Random(seed+819414)
    def ask(w):
        return [g*v+b+r.gauss(0,.32) for v in render(truth,w)]
    purchase=0
    if rule=='active':
        start=time.process_time()
        tape=rival.buyer(ask)
        purchase=time.process_time()-start
        x,y=tape['x'],tape['y']
        assert len(x)==len(y)==len(tape['events'])==32
        for k,e in enumerate(tape['events']):
            assert e['before']==rival._hash([x[:k],y[:k],x[k]])
            assert len(e['forecast'])==8
            if 2<=k<=12:
                assert k in [v//9 for v in x[k][:2]]
        json.dumps(tape,allow_nan=False)
    else:
        x=[row.copy() for row in rival.OPEN]
        for n in range(2,32):
            if rule=='step' and n<13:
                w=[9*q.choice((n,1))+q.randrange(9)for _ in range(8)]
            elif rule=='up' and n<13:
                w=[9*q.choice((n,q.randrange(1,n+1)))+q.randrange(9)for _ in range(8)]
            else:
                w=q.choices(range(117),k=8)
            x.append(w)
        y=[ask(w) for w in x]
    return truth,g,b,x,y,purchase


def fit(model,x,y):
    raw=np.array([v for w in x for v in render(model,w)])
    obs=np.ravel(y)
    sig=raw-raw.mean()
    gain=(sig@obs)/(sig@sig) if sig@sig else 0.
    return gain,obs.mean()-gain*raw.mean()


def run(seed,m,rule,clock):
    truth,g,b,x,y,purchase=acquire(seed,m,rule)
    clock['buyer']=max(clock['buyer'],purchase)
    rng=random.Random(10823+seed)
    goals=[rng.choices(range(117),k=L) for L in (12,16) for _ in range(64)]
    true=np.array([v*g+b for w in goals for v in render(truth,w)])
    for n in (16,32):
        start=time.process_time()
        model,work=rival.solve(x[:n],y[:n])
        secs=time.process_time()-start
        clock[str(n)]=max(clock[str(n)],secs)
        json.dumps(work,allow_nan=False)
        if n==16:
            frozen=model
        def score(s):
            gain,bias=fit(s,x[:n],y[:n])
            yh=np.array([v*gain+bias for w in goals for v in render(s,w)])
            return round(float(np.maximum(0,1-np.abs(true-yh)*.5).mean()),6)
        contrast=witness(truth,model)
        if contrast:
            assert render(truth,contrast)!=render(model,contrast)
        yield dict(seed=seed,rule=rule,law=m,n=n,pick=model[0],contrast=contrast,
                   exact=truth==model,Q=score(model),peak=score(work['peak']),
                   medoid=score(work['medoid']),known=score(truth),frozen=score(frozen),
                   expanded=work['expansions'],early=work['bounded'],ticks=work['expansion_ticks'])


if __name__=='__main__':
    clock={'16':0.,'32':0.,'buyer':0.}
    receipts=[]
    for seed in range(87305,87308):
        for rule in ('active','uniform','step','up'):
            modes=(3,2,1,0) if rule=='active' else (3,2)
            for m in modes:
                receipts.extend(run(seed,m,rule,clock))
    clock['peak_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(receipts,separators=(',',':'),sort_keys=True))
    print(json.dumps(clock,sort_keys=True),file=sys.stderr)
