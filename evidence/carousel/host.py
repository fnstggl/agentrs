"""List-based physical simulator and goal source, separate from the D01 lowering."""
import numpy as np
from .records import RULES,require
from .port import BASE


def device(g,k):
    require(k in RULES,'case')
    if k in RULES[:2]:
        return [[0]+BASE for _ in range(6)],'Direct',int(k=='Code')
    rng=np.random.default_rng(g)
    rows=rng.integers(-1,2,size=(6,7)).tolist()
    return [[0]+r for r in rows],k,int(rng.integers(7))


def motion(d,commands):
    rows,law,c=d
    pos=list(range(0,12,2))
    holds=[False]*6
    for a in commands:
        prop=[p if h else (p+r[a])%13 for r,p,h in zip(rows,pos,holds,strict=True)]
        if law=='Yield':
            pos=[p if prop.count(t)>1 else t for p,t in zip(pos,prop,strict=True)]
        else:
            pos=prop
            if law=='Dwell':
                holds=[not h and prop.count(t)>1 for h,t in zip(holds,prop,strict=True)]
    return pos,holds


def answer(d,word):
    pos,_=motion(d,word[:-1])
    return (sum((t-word[-1])%13<4 for t in pos)+d[2])%7


def goals(g,k):
    rng=np.random.default_rng([531274,g])
    d=device(g,k)
    result=[]
    for n in (8,11):
        x=np.column_stack((rng.integers(8,size=(128,n)),rng.integers(13,size=128))).tolist()
        result.append((x,[answer(d,v) for v in x]))
    return result


def reference(d):
    return [RULES.index(d[1])-2,[row[1:] for row in d[0]]]
