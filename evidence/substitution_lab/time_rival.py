"""A stronger cheap control. Same forecast objective, vectorized batch random search.
CPU per start includes generation and selection. Give each random restart
at least the archived planner time. Exclude shared table construction.
"""
from .bindings import catalog,table,predict
from .diagnostic_test import donors
from .planning_check import equal
from time import process_time_ns as clock
import numpy as np
import json,sys

def run(bank,weights,seed,ns):
    start=clock()
    rng=np.random.default_rng(seed)
    T=np.array(bank,dtype=np.int16)
    i=np.arange(len(T))
    wt=np.asarray(weights,dtype=np.int64)
    best=-1
    count=0
    while clock()-start<ns or not count:
        words=rng.integers(6,size=(12,2048))
        q=np.zeros((2048,len(T)),np.int16)
        reply=np.zeros_like(q)
        for symbols in words:
            nxt=T[i,q,symbols[:,None]]
            reply=reply*2+nxt[:,:,0]
            q=nxt[:,:,1]
        # Count each pair only once. Avoid a dense 4096-column histogram.
        a,b=np.tril_indices(len(T),-1)
        scores=2*((reply[:,a]!=reply[:,b])@(wt[a]*wt[b]))
        k=np.argmax(scores)
        if scores[k]>best:
            best=int(scores[k])
            winner=words[:,k].tolist()
        count+=len(scores)
    return dict(word=winner,score=best,count=count,elapsed=clock()-start)

def measure(c):
    models=[catalog(d) for d in donors()]
    bank=[table(models,a) for a in c['support']]
    wt=[a[2] for a in c['support']]
    ns=c['offer']['elapsed']
    out=[]
    for seed in range(8130,8146):
        row=run(bank,wt,seed,ns)
        labels=[predict(g,row['word']) for g in bank]
        check=sum(p*q for x,p in zip(labels,wt) for y,q in zip(labels,wt) if x!=y)
        assert check==row['score']
        success=0
        for g,z,y in zip(bank,wt,labels):
            j=max((i for i,x in enumerate(labels) if x==y),key=wt.__getitem__)
            success+=int(equal(g,bank[j]))*z
        row.update(success_mass=success,seed=seed,groups=len(set(map(tuple,labels))))
        out.append(row)
    return dict(planner_ns=ns,runs=out)
if __name__=='__main__':
    with open(sys.argv[1]) as f:print(json.dumps(measure(json.load(f)),indent=1))
