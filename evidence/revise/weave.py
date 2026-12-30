"""Measure local operations and compose them into larger rival explanations.

No identities or host labels are used in practice. Enumerate the resulting
distribution in function space. Query honest differences even after finding a
perfect fit. Use a posterior medoid for export, never a table of full traces.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from math import comb
import sys,json,time
import numpy as np
from .tags import d, value, factor, rebind, View, build, export, rank
from . import traffic, pool
from .tagstudy import score, study
from .transfer import ast

@lru_cache(None)
def prior(seed=3257,N=512):
    rng=np.random.default_rng(seed)
    x=d.cube(2)[:,::-1].astype(float)
    # Training simulator. Two consequences under random threshold changes
    # or an interval. Expose only sensed responses to the estimator.
    m=rng.uniform(-.5,1.5,(2,N))
    lo=rng.random(N)*np.maximum(.01,m.sum(0))
    hi=lo+rng.uniform(.1,2,N)
    hi[rng.random(N)<.75]=np.inf
    q=x@m
    response=((lo<q)&(q<hi)).astype(int)
    scrambled=np.stack([rng.permutation(col) for col in response.T]).T
    return learn(response),learn(scrambled)

def learn(replies):
    # Collapse a fully observed practice experiment to its measured role.
    # A positive symmetric pseudocount retains never-observed alternatives.
    binary=(1<<np.arange(4))@replies
    return tuple(int(n+1) for n in np.bincount(binary,minlength=16))

flat=(1,)*16
@lru_cache(None)
def grammar(k,counts):
    """Exact masses, summed over all orders and disjoint binary decompositions."""
    x=d.cube(k)[:,::-1].astype(int)
    base=1<<np.arange(len(x))
    mask=(1<<len(x))-1
    @lru_cache(None)
    def program(cols):
        if len(cols)==1:
            return {int(base@x[:,cols[0]]):1.}
        weights=defaultdict(float)
        for j in range(1,len(cols)):
            for left in combinations(cols,j):
                right=tuple(i for i in cols if i not in left)
                mix=1/comb(len(cols),j)
                for p,u in program(left).items():
                    for q,v in program(right).items():
                        cells=((~p&~q)&mask,p&~q,~p&q,p&q)
                        for op,n in enumerate(counts):
                            if (op&3)==op>>2 or op&5==(op>>1)&5:continue
                            code=sum(c for b,c in enumerate(cells) if op>>b&1)
                            weights[code]+=n*u*v*mix
        total=sum(weights.values())
        return {c:p/total for c,p in weights.items()}
    t=program(tuple(range(k)))
    # Polarity can be fitted afresh downstream.
    codes=sorted(set(t)|{mask^x for x in t})
    probabilities=np.array([.5*(t.get(c,0)+t.get(mask^c,0)) for c in codes])
    return np.array(codes,dtype=np.int64),probabilities

def catalogue(s,ix,y):
    # Compact candidate universe represented by a row number and <=16 bits.
    # Discard a port set if any acquired pair witnesses a collision.
    supports=s.bank(ix,y)[0]
    rows=[];bits=[];ids=[]
    for k in range(1,5):
        z=supports[s.k[supports]==k]
        if not len(z):continue
        shifts=1<<s.sig[z][:,ix].astype(np.int64)
        known=np.bitwise_or.reduce(shifts,axis=1)
        truth=np.bitwise_or.reduce(shifts*np.array(y)[None,:],axis=1)
        codes=grammar(k,flat)[0]
        for i in range(0,len(z),96):
            a,b=np.where((known[i:i+96,None]&codes[None,:])==truth[i:i+96,None])
            rows.extend(z[i+a]); bits.extend(codes[b]); ids.extend(b)
    return tuple(np.array(r,dtype=int) for r in (rows,bits,ids))

class Posterior:
    def __init__(self,s,ix,y):
        self.s=s
        self.raw,self.codes,self.indices=catalogue(s,ix,y)

    def hear(self,j,label):
        keep=((self.codes>>self.s.sig[self.raw,j])&1)==label
        self.raw=self.raw[keep]
        self.codes=self.codes[keep]
        self.indices=self.indices[keep]

    def mean(self,counts):
        if not len(self.raw):return None
        mass=np.zeros(len(self.raw))
        for k in range(1,5):
            idx=self.s.k[self.raw]==k
            if idx.any():
                mass[idx]=grammar(k,counts)[1][self.indices[idx]]/comb(len(self.s.X[0]),k)
        w=mass/mass.sum()
        p=np.zeros(self.s.n)
        for j in range(0,len(w),1024):
            sl=slice(j,j+1024)
            z=(self.codes[sl,None]>>self.s.sig[self.raw[sl]])&1
            p+=w[sl]@z
        return p

    def choose(self,used,counts):
        p=self.mean(counts)
        if p is None:return None
        # Compare likely next replies of distinct explanations. Tiny rounding
        # keeps perfect ties deterministic across BLAS layouts.
        u=np.round(p*(1-p),12)
        u[list(used)]=-1
        j=int(u.argmax())
        return j,float(p[j])

    def emit(self,counts):
        p=self.mean(counts)
        if p is None:return None
        utility=[]
        for j in range(0,len(self.raw),1024):
            sl=slice(j,j+1024)
            z=(self.codes[sl,None]>>self.s.sig[self.raw[sl]])&1
            utility.extend(z@(2*p-1))
        i=int(np.round(utility,12).argmax())
        cols=self.s.cols[self.raw[i]]
        b=(self.codes[i]>>np.arange(1<<len(cols)))&1
        return rebind(factor(b,len(cols)),cols)

def buy(view,first,read,counts=None):
    if counts is None: counts=prior()[0]
    ids=list(map(int,first))
    y=[read(i) for i in ids]
    h=Posterior(view.space,view.rev[ids],y)
    log=[]
    for step in range(8,32):
        move=h.choose(set(view.rev[ids]),counts)
        if move is None:
            from .tags import query
            m=build(view.space,view.rev[ids],y)
            move=query(view.space,m,None,set(view.rev[ids]))
        j,p=move
        i=int(view.rep[j])
        log.append([i,round(p,9),len(h.raw)])
        ids.append(i)
        y.append(read(i))
        h.hear(j,y[-1])
    return ids,y,log

def augment(v,words,row):
    tic=time.process_time()
    X,Y,first=traffic.episode(row['kind'],row['seed'])
    ids,y=row['ids'],row['y']
    counts,shuffle=prior()
    new={}
    row['plausible']=[]
    for n,suffix in ((16,''),(32,'_32')):
        h=Posterior(v.space,v.rev[ids[:n]],y[:n])
        row['plausible'].append(len(h.raw))
        for tag,prior_counts in [('weave',counts),('flat',flat),('scramble',shuffle)]:
            trial=h.emit(prior_counts)
            new[tag+suffix]=trial if trial is not None else ast(row['trees']['pool'+suffix])
    row['trees'].update(new)
    row['scores'].update(score(v,words,Y,ids,y,new))
    row['composition_cpu']=time.process_time()-tic
    return row

def run(buyers):
    X=traffic.episode('unchanged',0)[0]
    v=View(X)
    words=tuple(map(tuple,X[v.rep].tolist()))
    for r in buyers:
        yield augment(v,words,r)

if __name__=='__main__':
    from .tags import train
    if len(sys.argv)>1:
        group=map(json.loads,open(sys.argv[1]))
    else:
        group=study(range(50,66),train()[0],'contrast',buy)
    for r in run(group):
        print(json.dumps(r,separators=(',',':')),flush=True)
