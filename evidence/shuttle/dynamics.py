"""Public model predictions. A state is eight marks plus an optional high bit."""
from functools import lru_cache
import numpy as np
from lab.shuttle import validate


@lru_cache(maxsize=64)
def matrix(p):
    s=np.arange(256,dtype=np.uint16)
    y=np.zeros_like(s)
    for i,j in enumerate(p):
        y|=((s>>j)&1)<<i
    return y


def transition(spec):
    validate(spec)
    kind,p,s,t,_=spec
    n=512 if kind=='memory' else 256
    u=np.arange(n,dtype=np.uint16)
    rows=np.empty((n,3),np.uint16)
    for x,order in enumerate(p):
        f=matrix(order)
        z=f[u&255]
        if x==s:
            v=matrix(tuple(order.index(i) for i in range(8)))
            z=np.where((u>>(8 if kind=='memory' else t))&1,v[u&255],z)
        if kind=='memory':
            z|=(u&256)^(256*int(x==t))
        rows[:,x]=z
    return rows


def simulate(spec,starts,words):
    """One packed reply per submitted word, first observation in the low bit."""
    tr=transition(spec)
    values=starts
    packed=np.zeros(len(starts),dtype=np.uint16)
    for j,x in enumerate(words.T):
        values=tr[values,x]
        packed|=((values&1)^spec[-1])<<j
    return packed


def difference(left,right,limit=None):
    """Shortest separating press history with any public load. No scoring data."""
    a,b=transition(left).tolist(),transition(right).tolist()
    pairs=[(i,i,i,()) for i in range(256)]
    visited={(i,i) for i in range(256)}
    for i,j,u,w in pairs:
        if limit is not None and len(w)>=limit:
            break
        for x in range(3):
            f,g=a[i][x],b[j][x]
            if (f&1)^left[-1]!=(g&1)^right[-1]:
                return u,w+(x,)
            if (f,g) not in visited:
                visited.add((f,g))
                pairs.append((f,g,u,w+(x,)))
    return None
