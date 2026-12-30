"""Generate small recurrent circuits and preserve uncertain coordinates under a cell cap."""
from itertools import product
import numpy as np
from .graph import check
from .reserve import freeze
from .export import compile_table
from .posterior import signature
import json

# All reachable binary memory transitions. No output expression list.
T=np.array([np.array(x).reshape(2,4) for x in product((0,1),repeat=8) if any(x[:4])],np.int16)
I,J=np.triu_indices(len(T),1)
class Bill:
    def __init__(self): self.totals={}
    def add(self,phase,**kw):
        for k,v in kw.items(): self.totals[k]=self.totals.get(k,0)+v

def signals(words):
    # Zero-padded synchronous rollouts, using a no-op for an ended experiment.
    S=np.zeros((len(T),len(words)),np.int16)
    code=np.full((max(map(len,words)),len(words)),4,np.int16)
    for j,w in enumerate(words): code[:len(w),j]=w
    table=np.concatenate((T,np.broadcast_to(np.arange(2)[None,:,None],(len(T),2,1))),axis=2)
    for row in code:
        S=table[np.arange(len(T))[:,None],S,row]
    return S

def tables(addr,labels,ncell):
    counts=np.zeros((len(addr),ncell),np.int16)
    idx=np.arange(len(addr))
    for row,y in zip(addr.T,labels,strict=True):
        counts[idx,row]+=2*y-1
    loss=(len(labels)-np.abs(counts).sum(1))//2
    return loss,counts

def generate(X,idx,y,expand=False):
    # If a single bit suffices, keep the smallest class. Otherwise generate
    # pairs of independent transitions. Infer arbitrary joint readout from data.
    M=X[:,idx]
    err,v=tables(M,y,2)
    if not expand and not err.min():
        a=np.flatnonzero(err==0)
        return a,a,v[a],0
    err,v=tables(M[I]*2+M[J],y,4)
    a=np.flatnonzero(err==err.min())
    return I[a],J[a],v[a],int(err.min())

def probe(X,idx,y,offers,expand):
    a,b,v,loss=generate(X,idx,y,expand)
    at=X[a][:,offers]
    if v.shape[1]>2: at=2*at+X[b][:,offers]
    vote=v[np.arange(len(v))[:,None],at]
    # Unobserved cells have equal odds. Stop on no disagreement.
    p=(np.sign(vote).mean(0)+1)/2
    j=int(np.argmin(abs(p-.5)))
    return offers[j],float(p[j]),len(a),loss

def acquire(X,ask,blind=False,expand=True):
    idx=list(range(8))
    y=[ask(i) for i in idx]
    events=[]
    for t in range(8):
        choices=[i for i in range(8,56) if i not in idx]
        j,p,n,loss=probe(X,idx,y,choices,expand)
        if blind or p in (0,1): j=choices[0]
        events.append([j,p,n,loss,int(blind or p in (0,1))])
        idx.append(j)
        y.append(ask(j))
    return idx,y,events

def fit_addr(addr,y,m):
    _,v=tables(addr[None,:],y,m)
    return (v[0]>0).astype(int)

def options(X,idx,y,expand=True):
    # Summarize surviving hypotheses as distinct recurrent coordinates.
    a,b,v,loss=generate(X,idx,y,expand)
    support=np.bincount(np.r_[a,b],minlength=len(T))
    # Pick representatives by overlap with other survivors. At most 8 pairs.
    ids=np.argsort(-(support[a]+support[b]),kind='stable')[:8]
    pairs=list(dict.fromkeys(tuple(sorted(set([int(a[j]),int(b[j])]))) for j in ids))
    positions=np.argsort(-support,kind='stable')[:10]
    candidates=list(pairs)
    for pair in pairs[:4]:
        for j in positions:
            if support[j] and j not in pair:
                candidates.append(tuple(sorted((*pair,int(j)))))
    candidates=list(dict.fromkeys(candidates))
    # Future query mix is public, its outcomes are hidden.
    P=X[a]
    if v.shape[1]>2: P=2*P+X[b]
    votes=v[np.arange(len(v))[:,None],P]
    pred=(np.sign(votes).mean(0)+1)/2
    cohort=np.r_[8:72]
    feats=[]
    for c in candidates:
        addr=np.array([2**i for i in range(len(c))])@X[list(c)]
        m=2**len(c)
        q=addr[cohort]
        counts=np.bincount(addr[idx],minlength=m)
        pt=np.bincount(q,weights=pred[cohort],minlength=m)
        nt=np.bincount(q,minlength=m)-pt
        z=fit_addr(addr[idx],y,m)[q]
        freq=support[list(c)]/len(a)
        fit=((pred[cohort]*z+(1-z)*(1-pred[cohort]))).mean()
        ideal=np.maximum(pt,nt).sum()/len(q)
        unseen=(counts[q]==0).mean()
        uncertain=(1/(1+counts[q])).mean()
        feats.append([1,len(c),freq.sum(),freq.min(),freq.max(),fit,ideal,unseen,uncertain,
                      ideal-fit,fit*uncertain,unseen*ideal,1/len(a),loss])
    return candidates,np.array(feats),len(a)

def body(c,bill):
    parts=[dict(graph=T[j].tolist(),labels=[0,1]) for j in c]
    frozen=freeze(parts,bill,cap=8)
    check(frozen is not None)
    return json.loads(frozen)

def deploy(graph,rows):
    counts=[0]*len(graph)
    for w,a in rows:
        i=0
        for u in w: i=graph[i][u]
        counts[i]+=2*a-1
    return compile_table(graph,[int(v>0) for v in counts]).dump()
