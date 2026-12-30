"""Evolution of expression trees with shared anonymous binary laws.
Read-once grammar, with every leaf consumed exactly once. Positive inputs.
No access to target, host netlist, unseen outputs, or external solver state.
"""
from functools import lru_cache
import numpy as np

def law(op,a,b):
    return a+b if op==0 else (a*b)/(a+b)

def calc(t,x):
    if isinstance(t,int):return x[:,t]
    return law(t[0],calc(t[1],x),calc(t[2],x))

def fit(v,y):
    # The first two observations are the uniform low/high calibration runs.
    # Use all available reports for an affine least squares calibration.
    u=v-v.mean(-1,keepdims=True)
    a=(u@y)/np.maximum((u*u).sum(-1),1e-14)
    return a,y.mean()-a*v.mean(-1)

def canonical(t):
    if isinstance(t,int):return t
    op=t[0]
    def parts(s):
        if isinstance(s,int) or s[0]!=op:return [s]
        return parts(s[1])+parts(s[2])
    group=sorted((canonical(z) for z in parts(t)),key=str)
    r=group.pop()
    while group:r=(op,group.pop(),r)
    return r

def encode(t,d):
    steps=[]
    def put(t):
        if isinstance(t,int):return t
        o,a,b=t
        i,j=put(a),put(b)
        steps.append((o,i,j))
        return d+len(steps)-1
    assert put(t)==2*d-2
    return steps

def decode(steps):
    l=list(range(len(steps)+1))
    for o,a,b in steps:l.append((int(o),l[int(a)],l[int(b)]))
    return l[-1]

def fresh(d,n,rng):
    # An agglomeration history is a list of pair indices into the shrinking forest.
    arr=rng.integers(0,2,(n,d-1,3))
    for i in range(d-1):
        arr[:,i,1]=rng.integers(d-i,size=n)
        arr[:,i,2]=rng.integers(d-i-1,size=n)
    return arr

def to_steps(pop):
    n,d=len(pop),pop.shape[1]+1
    z=np.arange(n)
    roots=np.tile(np.arange(d),(n,1))
    steps=pop.copy()
    for i in range(d-1):
        a=pop[:,i,1]
        b=pop[:,i,2]+(pop[:,i,2]>=a)
        a,b=np.minimum(a,b),np.maximum(a,b)
        steps[:,i,1]=roots[z,a]
        steps[:,i,2]=roots[z,b]
        roots[z,a]=d+i
        roots[z,b]=roots[:,d-i-1]
    return steps

def values(steps,x):
    n,d=len(steps),x.shape[1]
    z=np.arange(n)
    v=np.empty((2*d-1,n,len(x)))
    v[:d]=x.T[:,None,:]
    for i in range(d-1):
        op,a,b=steps[:,i].T
        u,w=v[a,z],v[b,z]
        v[d+i]=np.where(op[:,None]==0,u+w,u*w/(u+w))
    return v[-1]

class Search:
    def __init__(self,d,seed,size=256):
        self.rng=np.random.default_rng(seed)
        self.n=size
        self.d=d
        self.pop=fresh(d,size,self.rng)
        self.work=0
        self.scored=0
        self.accepted=0

    def score(self,pop,x,y):
        v=values(to_steps(pop),x)
        a,b=fit(v,y)
        self.scored+=len(pop)
        self.work+=len(pop)*len(y)*(self.d-1)
        return np.mean(((v*a[:,None]+b[:,None])-y)**2,axis=1)/(y[1]-y[0])**2

    def go(self,x,y,rounds):
        loss=self.score(self.pop,x,y)
        n,d,r=self.n,self.d,self.rng
        j=np.arange(n)
        for step in range(rounds):
            m=self.pop.copy()
            # Tournament across chains, otherwise preserve alternative parents.
            if step%8==7:
                other=r.integers(n,size=n)
                use=loss[other]<loss
                m[use]=self.pop[other[use]]
            i=r.integers(d-1,size=n)
            p=r.integers(3,size=n)
            scale=np.where(p==0,2,d-i-(p==2))
            m[j,i,p]=(m[j,i,p]+r.integers(1,np.maximum(scale,2)))%scale
            score=self.score(m,x,y)
            take=score<=loss*(1+1e-13)
            self.pop[take]=m[take]
            loss[take]=score[take]
            self.accepted+=int(take.sum())
        self.loss=loss
        return self

    def result(self):
        return canonical(decode(to_steps(self.pop[[self.loss.argmin()]])[0]))
