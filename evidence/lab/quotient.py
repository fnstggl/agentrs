"""Infer interchangeable channels, then synthesize refinements by intersecting groups.
The only input token is an integer encoding nine simultaneous binary sensors.
No layout, device class or target operation enters the learner.
"""
from itertools import product,combinations
from functools import lru_cache
import json
import numpy as np
from .graph import Program,check

X=((np.arange(512)[:,None]>>np.arange(9))&1).astype(np.int16)
ROOT=(511,)

def partition(groups):
    g=tuple(sorted(int(x) for x in groups if x))
    check(sum(g)==511 and min(g)>0 and all(not (a&b) for a,b in combinations(g,2)))
    return g

def meet(a,b):
    return partition(x&y for x in a for y in b)

def algebra(memory):
    learned=list(dict.fromkeys([ROOT]+list(memory)))
    return learned,list(dict.fromkeys(learned+[meet(a,b) for a,b in combinations(learned,2)]))

def counts(g):
    partition(g)
    return X@X[list(g)].T

@lru_cache(None)
def votes(k):
    return np.array(list(product(range(1,6),repeat=k)),dtype=np.int16)

def family(g):
    C=counts(g)
    w=votes(len(g))
    labels=(w@(2*C-C[511]).T>=0)
    # Simplicity order also fixes the extrapolation tie for a fresh fit.
    _,j=np.unique(np.packbits(labels,axis=1),axis=0,return_index=True)
    j=sorted(j,key=lambda i:(int(w[i].sum()),int(w[i].max()),int(i)))
    return labels[j],w[j]

def learn(episodes):
    """Every unordered two-way split, including irrelevant singleton groups.
    Fit groups from labels. Don't inspect any test labels or camera coordinates.
    """
    groups=[ROOT]+[partition((j,511^j)) for j in range(1,256)]
    best=[None]*len(episodes)
    work=0
    for g in groups:
        p,w=family(g)
        for i,rows in enumerate(episodes):
            idx,y=zip(*rows)
            err=(p[:,idx]!=y).sum(1)
            v=(int(err.min()),len(g),g)
            if best[i] is None or v<best[i]:best[i]=v
            work+=p.size
    return tuple(x[2] for x in best),best,work

def geometry(g):
    return json.dumps(partition(g),separators=(',',':'))

def refit(raw,rows):
    g=tuple(json.loads(raw))
    check(raw==geometry(g))
    i,y=zip(*rows)
    check(i[0]==0)
    preds,w=family(g)
    err=(preds[:,i]!=(np.array(y)^y[0])).sum(1)
    pick=int(err.argmin())
    return w[pick].tolist(),int(y[0]),int(err[pick])

def emit(raw,head,cut=False):
    g=tuple(json.loads(raw))
    check(raw==geometry(g))
    w,flip,_=head
    check(len(g)==len(w))
    # Build a projection from channel summations. Only the last lookup can
    # change at refit. The cut removes a single wire feeding the count graph.
    ops=[['input'],['constant',0]]
    def node(*args):
        ops.append(list(args))
        return len(ops)-1
    addr=1
    radices=[]
    # Use a fixed channel for the wire ablation, chosen independently of labels.
    for mask in g:
        cnt=1
        for j in range(9):
            if mask>>j&1:
                pixel=node('gather',0,X[:,j].tolist())
                cnt=node('combine',cnt,1 if cut and j==0 else pixel)
        r=mask.bit_count()+1
        radices.append(r)
        addr=node('combine',node('affine',addr,r,0),cnt)
    table=[flip^int(sum(a*(2*c+1-r) for a,r,c in zip(w,radices,z))>=0)
           for z in product(*map(range,radices))]
    out=node('gather',addr,table)
    return Program(dict(initial=[],nodes=ops,out=out))

class Bank:
    def __init__(self,groups):
        self.groups=groups
        self.size=0
        self.blocks=[]
        for g in groups:
            p,w=family(g)
            self.blocks.append(p)
            self.size+=len(votes(len(g)))*512
        allp=np.concatenate(self.blocks)
        u,j=np.unique(np.packbits(allp,axis=1),axis=0,return_index=True)
        self.p=allp[np.sort(j)]
        self.size+=allp.size

    def choose(self,rows):
        # Choose the smallest compatible geometry. If contradicted, preserve
        # the miss and choose the lowest empirical error under the cap.
        x,y=zip(*rows)
        target=np.array(y)^y[0]
        record=[]
        for g,p in zip(self.groups,self.blocks):
            miss=int((p[:,x]!=target).sum(1).min())
            record.append((miss,len(g),g))
        return geometry(min(record)[2]),record

    def next(self,rows):
        x,y=zip(*rows)
        miss=(self.p[:,x]!=(np.array(y)^y[0])).sum(1)
        ok=self.p[miss==miss.min()]
        # Maximize expected reduction in Hamming error of the predictive
        # majority. Tie-break by predictive entropy then shortest bit pattern.
        positive=ok.sum(0,dtype=int)
        m=len(ok)
        counts=ok.astype(float).T@ok.astype(float)
        b=positive[:,None]-counts
        score=np.minimum(counts,b).sum(1)+np.minimum(positive-counts,m-positive[:,None]-positive+counts).sum(1)
        score=score*(m+1)+abs(2*positive-m)
        score[list(x)]=np.inf
        j=int(score.argmin())
        return j,(m,int(positive[j]),int(miss.min())),len(ok)*512**2

    def blind(self,first):
        # Greedy fixed experimental design from the same learned groups.
        # At every step average over every response branch, never inspect
        # the recipient after the commissioning block.
        i,y=zip(*first)
        miss=(self.p[:,i]!=(np.array(y)^y[0])).sum(1)
        p=self.p[miss==miss.min()]
        ids=np.zeros(len(p),dtype=int)
        selected=list(i)
        for t in range(24):
            _,ids=np.unique(ids,return_inverse=True)
            ids=ids.ravel()
            split=np.zeros((ids.max()+1,512),int)
            np.add.at(split,ids,p)
            score=(split*(np.bincount(ids)[:,None]-split)).sum(0)
            score[selected]=-1
            j=int(score.argmax())
            selected.append(j)
            ids=2*ids+p[:,j]
        return selected[8:]
