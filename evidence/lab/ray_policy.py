"""Use compact forecasts until they agree or are falsified. Seek a
counterexample against their shared conclusions using the larger cone.
"""
import numpy as np
from .rays import Region,fit,compile_affine
from .quotient import geometry,refit,emit,check

def open_probe(r):
    f,amb=r.forecast()
    if not amb.any():return None
    # Query only one exemplar of a still ambiguous feature vector.
    _,idx=np.unique(r.z[amb],axis=0,return_index=True)
    ix=np.flatnonzero(amb)[idx]
    d=f[ix]
    best=None
    # A sign remains possible on side + if some original positive-side
    # vertex or intersection of a +/- ray pair has that sign. Redundant
    # section points are fine for feasibility checks.
    for i,j in enumerate(ix):
        hi=np.flatnonzero(d[i]>0)
        lo=np.flatnonzero(d[i]<0)
        edge=d[:,hi,None]*(-d[i,lo])+d[:,None,lo]*d[i,hi,None]
        r.work+=edge.size*2
        sign=(edge.min((1,2))<0,edge.max((1,2))>0)
        left=[]
        for mask in [d[i]>=0,d[i]<=0]:
            z=d[:,mask]
            left.append(int(((sign[0]|(z.min(1)<0))&(sign[1]|(z.max(1)>0))).sum()))
        key=(max(left),sum(left),-min(len(hi),len(lo)),int(j))
        if best is None or key<best:best=key
    return best[-1]

def ask(r,bank,rows):
    idx,y=zip(*rows)
    p=bank.p[(bank.p[:,idx]==(np.array(y)^y[0])).all(1)]
    if len(p)>1:
        # Integer predictions at a tie can disagree with the strict
        # separator only on its boundary. A tiny threshold shift makes
        # the finite predictions strict, so this question must be open.
        j,_,w=bank.next(rows)
        r.work+=w
        mode='compact'
    else:
        j=open_probe(r)
        mode='challenge'
    if j is None:return None
    f,amb=r.forecast()
    check(amb[j] and j not in idx)
    def witness(k):
        v=r.r.sum(0)
        a=abs(int(r.z[j]@v))+1
        return (v+a*r.r[k]).tolist()
    return (int(j),mode,len(p),int(p[:,j].sum()),witness(f[j].argmin()),witness(f[j].argmax()),int(amb.sum()))

def investigate(g,bank,first,read):
    r=Region(g)
    rows=[]
    trace=[]
    for j in first:
        rows.append((j,read(j)))
        check(r.add(j,rows[-1][1]^rows[0][1]))
    status='cap'
    while len(rows)<32:
        decision=ask(r,bank,rows)
        if decision is None:
            status='determined'
            break
        trace.append(decision)
        j=decision[0]
        rows.append((j,read(j)))
        if not r.add(j,rows[-1][1]^rows[0][1]):
            status='unsupported'
            break
    if status=='cap' and not r.forecast()[1].any():status='determined'
    return rows,trace,status,r.work

def deploy(g,rows,cut=False):
    raw=geometry(g)
    head=refit(raw,rows)
    if head[2]==0:
        return emit(raw,head,cut),'compact'
    h=fit(g,rows)
    if h is not None:
        return compile_affine(g,h,cut),'affine'
    return emit(raw,head,cut),'unsupported'
