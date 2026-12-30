"""Distinguish disagreement amplitude from elimination of ambiguity.
Post-hoc challenge with a second, independent head implementation.
"""
import json
import numpy as np
from collections import Counter
from .live import deploy
from .bench import X,D,source,initial
from .laws import learn
from lab.circuit_induce import catalogue,value,complete,normed
from lab.circuit_active import options,inverse,compile_vm,Program

def rivals(lib,choices,x,lo,hi):
    # Merge by joint predictions before computing the ambiguity of each purchase.
    P=np.stack([value(lib,t,x) for t in choices])
    A=lo+(hi-lo)*(P-P[:,0:1])/(P[:,[-1]]-P[:,0:1])
    keep=[]
    for i,p in enumerate(A):
        if not any(np.max(abs(p-A[j]))<2.2e-6 for j in keep):
            keep.append(i)
    return A[keep]

def pick(A,ids):
    # For each possible truth count how many other functions can still
    # agree to meter precision after each question. Minimize the worst.
    seen=np.setdiff1d(np.arange(A.shape[1]),ids)
    counts=np.stack([(abs(A[:,seen]-row[seen])<=4.4e-6).sum(0) for row in A])
    best=np.lexsort((seen,-np.ptp(A[:,seen],axis=0),counts.sum(0),counts.max(0)))[0]
    return int(seen[best]),int(counts[:,best].max())

def analyze(row,common):
    lib,trees,table,forms=common
    h,s=row['seed'],row['side']
    _,Y=source(h)[s]
    ids=row['ids'][:15]
    assert ids[:8]==initial(h) and np.array_equal(Y[row['ids']+row['more']],row['reports']+row['later'])
    choices,_=inverse(*common,X,ids,Y[ids])
    A=rivals(lib,choices,X,*row['reports'][:2])
    old=row['ids'][-1]
    old_left=int((abs(A[:,old]-Y[old])<=2.2e-6).sum())
    new,worst=pick(A,ids) if len(A)>1 else (old,1)
    chosen=A[:,new]
    here=ids+[new]
    C,_=inverse(*common,X,here,Y[here])
    score=[]
    for n in (16,32):
        ask=here+list(np.random.default_rng(h+300).permutation(np.setdiff1d(np.arange(len(X)),here))[:16])
        observed=ask[:n]
        fresh,_=inverse(*common,X,observed,Y[observed])
        values=deploy([compile_vm(lib,t,D) for t in (C[0],fresh[0])])
        errors=[]
        for v in values:
            a,b=np.linalg.lstsq(np.column_stack([v[observed],np.ones(n)]),Y[observed],rcond=None)[0]
            errors.append(float(np.max(abs(v*a+b-Y))/abs(Y[-1]-Y[0])))
        score.append(errors)
    return dict(h=h,side=s,behaviors=len(A),before=old,remaining=old_left,best=new,worst=worst,forecasts=chosen.tolist(),observed=float(Y[new]),error=score)

if __name__=='__main__':
    lib,_=learn()
    common=(lib,*catalogue(lib,D),options(D))
    for row in map(json.loads,open('circuits/pilot.jsonl')):
        print(json.dumps(analyze(row,common)),flush=True)
