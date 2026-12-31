"""Independent list-based simulator. Keep draws and the goal set on this side."""
import numpy as np
from .records import RULES,require


def device(g,k):
    require(k in RULES,'case')
    if k in RULES[:2]:
        return [],k,int(k=='Code')
    r=np.random.default_rng(g)
    rows=[r.choice([j for j in range(12) if j!=i],3,replace=False).tolist()
          for i in range(12)]
    return rows,k,int(r.integers(2))


def answer(d,w,n=2):
    rows,k,c=d
    current=[(w>>i)%2 for i in range(12)]
    older=current
    if rows:
        for _ in range(1 if k=='Once' else n):
            prev=older if k=='Lag' else current
            older,current=current,[int(prev[i]+current[j]+current[h]>=2) for i,j,h in rows]
    return sum((a^c)<<i for i,a in enumerate(current))


def goals(g,k):
    d=device(g,k)
    rng=np.random.default_rng([614251,g])
    out=[]
    for n in (3,5):
        x=rng.integers(4096,size=128).tolist()
        out.append((x,[answer(d,w,n) for w in x]))
    return out


def reference(d):
    rows,k,_=d
    return [max(0,RULES.index(k)-1),rows]
