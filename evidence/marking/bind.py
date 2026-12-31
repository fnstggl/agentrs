"""Resolve the ports of newly fitted restrictions and export one of the resulting programs."""
import numpy as np
from .edits import PAIRS,ROLE,UNARY,signals,hold,proposals,count,apply
from .logic import choose
from .records import require,digest

LIMIT=24


def directed(i,j):
    return ['and',int(i),['not',int(j)]]


def memory(r,op='hold',term=None,position=-1):
    a,b,c,d=ROLE[r]
    fire,block=directed(a,b),directed(c,d)
    if term is not None:
        if position==1:
            fire=['and',fire,term]
        if position==2:
            block=['or',block,term]
    return [op,fire,block]


def fragment(j,op):
    if j<12:
        return j
    if j<24:
        return ['not',j-12]
    if j<UNARY:
        z=directed(*PAIRS[(j-24)%132])
        return z if j<156 else ['not',z]
    return memory(j-UNARY,op)


def syntax(code,op='track'):
    col,r,place,idx=code
    if r==-1:
        return col
    term=fragment(idx,op) if idx>=0 else None
    z=['and',memory(r,term=term,position=place),col]
    return ['and',z,term] if term is not None and place==0 else z


def materialize(code,x,y,op='track'):
    return choose(syntax(code,op),x,y)


def restrict(v,y,rows,factors,sites):
    # Use groups of eight to bound temporary buffers independently of bank size.
    out=[]
    for j in range(3):
        indices=np.flatnonzero(sites%3==j)
        for start in range(0,len(indices),8):
            ix=indices[start:start+8]
            sel=rows[sites[ix]//3]
            loss=proposals(v,y,sel,factors,j)
            g,a,b,p=signals(v,sel)
            original=count((g&p)^y)
            for q,t in enumerate(ix):
                k=int(loss[q].argmin())
                best=int(loss[q,k])
                if original[q]<=best:
                    k=-1
                    best=int(original[q])
                code=[int(sel[q,0]),int(sel[q,1]),j,k]
                out.append(dict(site=int(sites[t]),rank=int(t),code=code,loss=best,
                         before=int(original[q]),ties=int((loss[q]==best).sum()+(original[q]==best)),
                         exact=int((loss[q]==0).sum()),future=digest(loss[q].tobytes())))
    return sorted(out,key=lambda a:a['rank'])


def best(v,y,flag,parents,residual,offers):
    loss=int(count(v[flag]^y))
    code=[flag,-1,-1,-1]
    if len(parents):
        j=int(residual.argmin())
        if residual[j]<loss:
            col,r=map(int,parents[j])
            code=[col,r,-1,-1]
            loss=int(residual[j])
    for a in offers:
        if a['loss']<loss:
            code=a['code']
            loss=a['loss']
    return code,loss
