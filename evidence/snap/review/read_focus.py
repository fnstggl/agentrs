"""Exact graph-to-graph behavioral checks, examiner side only."""
from collections import deque
from functools import lru_cache
import json
import numpy as np
if __package__:
    from .read_world import binary,distance,fields,require,scalar
else:
    from read_world import binary,distance,fields,require,scalar


@lru_cache(maxsize=256)
def build(data):
    s=json.loads(data)
    handles=fields(s)
    q=np.arange(256)
    if s[0]:
        return np.zeros((1,256),int),(q[None,:]%16>=s[0]).astype(int)
    site,color=handles
    # Squared distances share x^2+y^2. Only compare the remainders.
    x,y=site%16,site//16
    score=x*x+y*y-2*((q[:,None]%16)*x+(q[:,None]//16)*y)
    weighted=score[None,:,:]-s[1]*np.eye(len(site),dtype=int)[:,None,:]
    transition=weighted.argmin(axis=2)
    return transition,color[transition]


def automaton(s):
    fields(s)
    return build(binary(s))


def separate(a,b,polarity=0):
    """Shortest distinguishing word or [] for exact equivalence from reset."""
    left,x=automaton(a)
    right,y=automaton(b)
    queue=deque([(0,0,[])])
    visited={(0,0)}
    while queue:
        i,j,word=queue.popleft()
        diff=np.flatnonzero(x[i]!=(y[j]^polarity))
        if len(diff):
            w=word+[int(diff[0])]
            require(scalar(a,w)[-1]!=(scalar(b,w)[-1]^polarity))
            return w
        for v,(k,l)in enumerate(zip(left[i].tolist(),right[j].tolist())):
            if (k,l) not in visited:
                visited.add((k,l))
                queue.append((k,l,word+[v]))
    return []


def capture(s):
    sites,color=fields(s)
    require(len(sites)==8 and s[1]==16 and color.sum()==4)
    prev=[]
    for i,p in enumerate(sites):
        for q in sites[:i]:
            require(distance(p,q)>=(16 if q==0 else 9))
        target=int(p)
        if distance(0,p)==16:
            require(p in (4,64))
            target+=1 if p==4 else 16
        prev.append(target)
    nxt,output=automaton(s)
    require(nxt[0,prev].tolist()==list(range(8)))
    d=distance(np.arange(256)[:,None],sites)
    gap=d[:,color==1].min(axis=1)-d[:,color==0].min(axis=1)
    require(max(abs(np.diff(gap.reshape(16,16),axis=i)).max()for i in (0,1))<=30)
    q=int(np.argmin(abs(gap)))
    require(abs(gap[q])<=15)
    def nearest(c):
        return int(np.where(color==c,d[q],1000).argmin())
    words=[[prev[nearest(i)],q]for i in (0,1)]
    require([scalar(s,w) for w in words]==[[0,0],[1,1]])
    latent=None
    for i in range(len(prev)):
        for j in range(i):
            if color[i]!=color[j]:
                continue
            delta=np.flatnonzero(output[i]!=output[j])
            if len(delta):
                token=int(delta[0])
                latent=[[prev[i],token],[prev[j],token]]
                a,b=[scalar(s,w)for w in latent]
                require(a[0]==b[0] and a[1]!=b[1])
                break
        if latent:
            break
    return dict(pair=words,gap=int(gap[q]),invisible=latent)
