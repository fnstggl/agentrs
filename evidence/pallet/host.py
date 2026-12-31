"""Stacking by vertical descent until the next unit move would violate clearance."""
import numpy as np
from .records import require,RULES
from .port import BASE,BOTTOM


def device(g,k):
    require(k in RULES,'installation')
    if k in RULES[:2]:
        return [BASE.copy() for _ in range(12)],int(k=='Code')
    r=np.random.default_rng(g)
    b=r.integers(19,size=11)
    t=r.integers(3,6,size=(11,3)).tolist()
    keys=r.integers(1,3,size=(11,2)).tolist()
    rows=[BASE.copy()]
    for i,row in enumerate(t):
        if k=='Slab':
            rows.append([0]*3+[max(row)]*3+[0,0])
        else:
            rows.append(BOTTOM[b[i]]+row+(keys[i] if k=='Keyed' else [0,0]))
    return rows,int(r.integers(-2,3))


def place(rows,w):
    h=[0]*7
    key=[0]*7
    for u in w:
        i,a=divmod(u,10)
        l,rev=divmod(a,2)
        v=rows[i]
        sites=[l+j for j in (range(2,-1,-1) if rev else range(3))]
        z=max(h)+1
        while z>0:
            for j,c in enumerate(sites):
                clearance=int(bool(key[c] and v[6] and key[c]!=v[6]))
                if z-1+v[j]<h[c]+clearance:
                    break
            else:
                z-=1
                continue
            break
        for j,c in enumerate(sites):
            h[c]=z+v[j+3]
            key[c]=v[-1]
        yield max(h[c]for c in sites),h.copy(),key.copy()


def answer(d,w):
    return [p+d[1]for p,h,k in place(d[0],w)]


def goals(g,k):
    d=device(g,k)
    r=np.random.default_rng([726284,g])
    out=[]
    for n in (12,16):
        x=r.integers(120,size=(64,n)).tolist()
        out.append((x,[answer(d,w) for w in x]))
    return out


def reference(d):
    rows,c=d
    if all(r==BASE for r in rows):
        return [0,[]]
    m=3 if any(r[6] for r in rows) else (2 if any(sum(r[:3]) or len(set(r[3:6]))>1
                                                    for r in rows) else 1)
    return [m,rows[1:]]
