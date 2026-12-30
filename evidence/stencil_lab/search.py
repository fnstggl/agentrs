"""Specialist conventional rival. Learner sees only paid pixels."""
import numpy as np
from itertools import combinations
from .circuit import SEATS
from time import process_time_ns

PAIRS=np.array(list(combinations(range(49),2)))
OLD=(None,None,0)

def number(v):
    return int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little')

def vote(x,m):
    # Bit-sliced count of five binary arrays. No binary division or rounding.
    a,b,c,d,e=x
    s=a^b^c
    t=(a&b)|(c&(a^b))
    u=s^d^e
    v=(s&d)|(e&(s^d))
    if m==2:return t|v
    if m==4:return t&v
    if m==3:return (t&v)|(u&(t|v))
    raise ValueError('threshold')

def support(X,y):
    # Covariance of each input with output, standardized by input variance.
    A=X.astype(float)
    A-=A.mean(0)
    z=y.astype(float)-y.mean()
    return (A.T@z)/np.maximum(1.,(A*A).sum(0))

def top(v,k):
    return np.sort(np.argpartition(-v,k-1,axis=-1)[...,:k],axis=-1)

def starts(c,K=96,penalty=.11):
    # Try every displacement, then alternate optimizing the two masks.
    # Linearized output weights are approximately a sum of translated
    # copies of the same footprint. Penalize excessive overlaps.
    M=c[SEATS]
    first=top(M[PAIRS].sum(1),5)
    combos=[]
    for _ in range(3):
        second=top(M[first].sum(1),5)
        coords=SEATS[first[:,:,None],second[:,None,:]].reshape(len(first),25)
        ix=np.sort(coords)
        score=c[coords].sum(1)-penalty*(ix[:,1:]==ix[:,:-1]).sum(1)
        combos.append((np.column_stack((first,second)),score))
        first=second
    pairs,values=map(np.concatenate,zip(*combos))
    _,uniq=np.unique(pairs,axis=0,return_index=True)
    ids=uniq[np.argsort(-values[uniq],kind='stable')[:K]]
    return [tuple(map(int,pairs[j])) for j in ids]

class Search:
    def __init__(self,X,y):
        self.n=len(y)
        self.x=[number(w) for w in X.T]
        self.y=number(y)
        self.cache={}
        self.reads=0
        self.tested={}
    def inside(self,a,t):
        if (a,t) not in self.cache:
            self.cache[a,t]=[vote([self.x[i] for i in row],t) for row in SEATS[:,a]]
            self.reads+=49
        return self.cache[a,t]
    def error(self,g):
        if g not in self.tested:
            a,b,t=g
            if a is None:q=self.x[84]
            else:
                v=self.inside(a,t)
                q=vote([v[i] for i in b],6-t)
                self.reads+=1
            err=(self.y^q).bit_count()
            self.tested[g]=min(err,self.n-err)
        return self.tested[g]
    def best(self):
        return min(self.tested,key=self.tested.get)
    def refine(self,start,rounds=2):
        g=start
        for _ in range(rounds):
            old=g
            # Replace a single incoming edge. Reversing inner and outer
            # is another competing move, not an equivalent permutation.
            a,b,t=g
            g=min((g,(b,a,t)),key=self.error)
            for level in (1,0):
                a,b,t=g
                src=g[level]
                choices=[g]
                for i in src:
                    for j in range(49):
                        if j not in src:
                            c=tuple(sorted((set(src)-{i})|{j}))
                            choices.append((a,c,t) if level else (c,b,t))
                g=min(choices,key=self.error)
            if old==g or self.error(g)==0:break
        return g

def solve(X,y,extra=2):
    start=process_time_ns()
    H=Search(X,y)
    H.error(OLD)
    c=support(X,y)
    initial=starts(c)
    for z in initial:
        a,b=z[:5],z[5:]
        for t in (2,3):
            H.error((a,b,t))
            H.error((b,a,t))
    top0=H.best()
    ranking=sorted((g for g in H.tested if g!=OLD),key=H.error)
    if H.error(top0):
        for g in ranking[:extra]:
            H.refine(g)
            if H.error(H.best())==0:break
    best=H.best()
    return best,dict(cpu_ns=process_time_ns()-start,initial=top0,initial_error=H.error(top0),
                     error=H.error(best),graphs=len(H.tested),votes=H.reads,exact=sum(x==0 for x in H.tested.values()))
