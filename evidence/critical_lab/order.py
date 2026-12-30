import ctypes as c
from collections import Counter
from paths import *
from pathlib import Path
from functools import lru_cache
lib=c.CDLL(str(Path(__file__).resolve().with_name('realize.so')))
ar=np.ctypeslib.ndpointer(dtype=np.uint64,ndim=1,flags='C_CONTIGUOUS')
lib.solve.argtypes=[c.c_uint64,c.c_uint64,ar,c.c_int,ar,np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags='C_CONTIGUOUS'),c.c_int,c.c_int,c.c_int,ar]

class Resolve:
    def __init__(self,b):
        self.b=b
        needs=sorted(b.req,key=len)
        self.bad=np.unique(b.forbidden).astype(np.uint64)
        self.choices=np.concatenate([CODE[w] for w in needs]).astype(np.uint64)
        self.sizes=np.array([len(w) for w in needs],np.int32)
        self.bills=Counter()
    def one(self,lo,hi,seed,budget=6000):
        out=np.zeros(2,np.uint64)
        rc=lib.solve(self.b.lo|int(lo),self.b.hi&int(hi),self.bad,len(self.bad),self.choices,
            self.sizes,len(self.sizes),int(seed),budget,out)
        self.bills['nodes']+=int(out[0])
        self.bills[{-1:'censored',1:'hit',0:'impossible'}[rc]]+=1
        return rc,int(out[1]) if rc==1 else None
    def possible(self,g):
        b=self.b
        return not (g&~b.hi or b.lo&~g or np.any((b.forbidden&~g)==0)) and all(np.any((CODE[w]&~g)==0) for w in b.req)
    def sample(self,prior,rng,old=()):
        b=self.b
        found=dict.fromkeys(g for g in old if self.possible(g))
        def generate(lo=0,hi=ALL):
            rc,g=self.one(lo,hi,rng.integers(2**31))
            if rc==1:found[g]=None
            return rc
        for _ in range(12):generate()
        # Demand a constructive dissent for every pair on which all
        # samples agree. Censor, do not certify, incomplete searches.
        unresolved=[]
        for v in rng.permutation(BIT[b.free]):
            bit=int(v)
            if not any(g&bit for g in found):
                if generate(bit)<0:unresolved.append(bit)
            if not any(not g&bit for g in found):
                if generate(0,ALL^bit)<0:unresolved.append(bit)
        if not found:raise RuntimeError('no viable order within budget')
        a=sorted(found,key=lambda g:float(abs(pairs(g)-prior).sum()))
        return a,unresolved

def design(bank,rng,goal,prior):
    # Generate legal numeric inputs, including deliberate attempts to
    # isolate dependencies that the entire previous beam might omit.
    edges=np.array([pairs(t) for t in bank])
    ids=np.where(edges.any(0)&~edges.all(0))[0]
    if not len(ids):return [0]*10,[0]*len(bank),0.,0
    pair=M[PAIR[ids]]
    draws=rng.integers(0,32,(128,10))
    rare=np.zeros((64,10),int)
    for row in rare:
        row[rng.choice(10,5,replace=False)]=[1,2,4,8,16]
    uncertain=pair.sum(0)>0
    focused=draws*uncertain
    x=np.vstack([pair,draws,rare,focused])
    # Utility is reduction in disagreement on fresh, unlabeled goals.
    # Successive bit edits of an offered experiment aim to partition
    # different predictions with a single total.
    programs=[paths(g) for g in bank]
    active=np.unique(np.concatenate(programs))
    address=np.zeros(B,int)
    address[active]=np.arange(len(active))
    routes=[address[p] for p in programs]
    def forecast(x):
        v=M[active]@x.T
        return np.array([v[r].max(0) for r in routes])
    z=forecast(goal)
    i,j=np.triu_indices(len(bank),1)
    dist=(z[i]!=z[j]).mean(1)
    prob=np.exp(-.3*(np.abs(edges-prior).sum(1)))
    prob=.7*prob/prob.sum()+.3/len(prob)
    wt=prob[i]*prob[j]*(dist+.02)
    def score(x):
        y=forecast(x)
        return (wt@(y[i]!=y[j]))/wt.sum(),y
    s,Y=score(x)
    best=int(s.argmax())
    query,seen,v=x[best].copy(),Y[:,best],float(s[best])
    used=len(x)
    for _ in range(3):
        if v>=1-1e-12:break
        mutate=np.tile(query,(96,1))
        mutate[np.arange(96),rng.integers(10,size=96)]=rng.integers(32,size=96)
        s,Y=score(mutate)
        used+=len(mutate)
        q=int(s.argmax())
        if s[q]>v:query,seen,v=mutate[q],Y[:,q],float(s[q])
    return query.tolist(),seen.tolist(),v,used
