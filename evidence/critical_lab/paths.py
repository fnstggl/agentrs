"""Learn a hidden parallel computation from an ordered sequence of scalar totals."""
import numpy as np
from itertools import combinations
N=10
B=1<<N
P=np.arange(B)
M=(P[:,None]>>np.arange(N))&1
I,J=np.array(list(combinations(range(N),2))).T
PAIR=(1<<I)+(1<<J)
D=M[:,I]*M[:,J]
BIT=np.left_shift(1,np.arange(len(I)))
CODE=D@BIT
ALL=(1<<len(I))-1

def maximal(masks):
    flags=np.zeros(B,bool)
    flags[masks]=True
    # downward closure even if the given family itself isn't downward closed
    small=np.zeros(B,bool)
    for i in reversed(range(N)):
        here=P[(P&(1<<i))==0]
        small[here]|=(flags|small)[here+(1<<i)]
    return P[flags&~small].tolist()

def paths(code):
    return maximal(P[(CODE&~int(code))==0])

def value(terms,x):
    return (M[terms]@np.atleast_2d(x).T).max(0)

def pairs(code):
    return (BIT&code)!=0

class Belief:
    """All subpaths must score <= every reading. Each reading needs a
    witness. Every pair inside a witness has to coexist in the final graph.
    A clique of comparable activities is a chain in any partial order.
    We use the clique property but relax orientability during search."""
    def __init__(self,tape):
        x,y=zip(*tape)
        self.x=np.array(x,dtype=int)
        self.y=np.array(y,dtype=int)-y[0]
        assert not self.x[0].any() and not self.y[0]
        z=M@self.x.T
        ok=(z<=self.y).all(1)
        self.lo=0
        self.hi=int(BIT[ok[PAIR]].sum())
        self.attempts=0
        self.forbidden=CODE[~ok]
        self.scored=z.size
        self.support=ok
        self.matches=(z==self.y).T
        while True:
            old=self.lo,self.hi
            feasible=ok&((CODE&~self.hi)==0)
            self.req=[P[m&feasible] for m in self.matches[1:]]
            for group in self.req:
                if not len(group):raise ValueError('contradiction')
                self.lo|=int(np.bitwise_and.reduce(CODE[group]))
            # Even one forbidden clique blocks its last outstanding edge.
            rem=self.forbidden&~self.lo
            if (rem==0).any():raise ValueError('impossible closure')
            self.hi&=~int(np.bitwise_or.reduce(rem[(rem&(rem-1))==0],initial=0))
            if old==(self.lo,self.hi):break
        self.free=pairs(self.hi&~self.lo)
        self.allowed=feasible
    def features(self):
        z=self.x[:,I]+self.x[:,J]
        slack=self.y[:,None]-z
        margins=np.sort(slack[1:],axis=0)
        degree=np.bincount(np.r_[I[pairs(self.lo)],J[pairs(self.lo)]],minlength=N)
        counts=np.array([D[w].mean(0) for w in self.req])
        feature=[np.ones(len(I)),margins[0]/32,margins[1]/32,margins.mean(0)/64,
                 (margins==0).sum(0),counts.max(0),counts.mean(0),counts.sum(0),
                 (degree[I]+degree[J])/10,D[self.allowed].sum(0)/self.allowed.sum(),
                 ((self.x[:,I]*self.x[:,J])/(1+self.y[:,None])**2).max(0)]
        a=np.array(feature).T
        return np.column_stack([a,a[:,1:]**2])
    def weights(self,w):
        a=1/(1+np.exp(-np.clip(self.features()@w,-20,20)))
        return np.where(self.free,a,pairs(self.lo).astype(float))
    def allowed_graph(self,code):
        self.attempts+=1
        return not np.any((self.forbidden&~code)==0)
    def complete(self,p,old,rng,n=32):
        # Rebuild invalidated covers, preserve consistent fragments of
        # prior completions and permit new pairs even without a win.
        offers={}
        need=sorted(self.req,key=len)
        unknown=BIT[self.free]
        for it in range(n):
            start=self.lo
            score=p.copy()
            if old and it%2:
                donor=old[(it//2)%len(old)]
                score=.55*p+.45*pairs(donor)
            noise=rng.gumbel(size=len(BIT)) if it else np.zeros(len(BIT))
            logit=np.log((score+.001)/(1.001-score))
            # Prefer compatible, compact witnesses. Backtrack on contradictions.
            left=[128]
            def solve(pos,code):
                if pos==len(need):return code
                w=need[pos]
                if ((CODE[w]&~code)==0).any():return solve(pos+1,code)
                ranks=D[w]@((logit+noise-1.4)*~pairs(code))
                for j in w[np.argsort(-ranks)]:
                    if not left[0]:return None
                    left[0]-=1
                    g=code|int(CODE[j])
                    if self.allowed_graph(g):
                        h=solve(pos+1,g)
                        if h is not None:return h
                return None
            g=solve(0,start)
            if g is None:continue
            offers[g]=None
            for j in np.argsort(-(logit+noise)):
                if not self.free[j] or (g&int(BIT[j])):continue
                if (score[j]>.5 if not it else rng.random()<score[j]):
                    new=g|int(BIT[j])
                    if self.allowed_graph(new):g=new
            offers[g]=None
        return sorted(offers,key=lambda g:float(np.sum(abs(pairs(g)-p))))
    def sparse(self):
        rest=set(range(len(self.req)))
        nodes=[]
        while rest:
            ids=np.zeros(B,int)
            for i in rest:ids[self.req[i]]+=1
            j=int(np.argmax(ids))
            rest={i for i in rest if j not in self.req[i]}
            nodes.append(j)
        return maximal(nodes+[1<<i for i in range(N)])
