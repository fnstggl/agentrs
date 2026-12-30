"""Infer latent equivalences from historical binary experiments. No environment import."""
import json
from itertools import combinations
import numpy as np
from .graph import Program

def canonical(x):
    d={}
    return tuple(d.setdefault(int(i),len(d)) for i in x)

def factors(experience):
    # Enumerate distinct historical cuts and their two-way refinements.
    cuts=sorted({canonical(x) for x in experience})
    paths={}
    for order in range(3):
        for group in combinations(cuts,order):
            ids=np.zeros(16,dtype=int)
            for cut in group:
                ids=ids*2+cut
            paths.setdefault(canonical(ids),group)
    out=[]
    for partition,recipe in paths.items():
        # Support from distinct other observations reconstructible from this refinement.
        count=sum(all(len({cut[i] for i,v in enumerate(partition) if v==s})==1
                      for s in set(partition)) for cut in cuts)
        out.append((partition,recipe,count-len(recipe)))
    return out

class Space:
    def __init__(self,a,b,mode='reuse'):
        self.left,self.right=factors(a),factors(b)
        def weights(side):
            w=np.array([1. if mode=='flat' else 2.**(6*support) for _,_,support in side])
            depth=np.array([len(x[1]) for x in side])
            for d in set(depth):
                w[depth==d]/=w[depth==d].sum()
            return w
        axes=[(i,j) for i,l in enumerate(self.left) for j,r in enumerate(self.right)
              if mode!='library' or max(len(l[1]),len(r[1]))<=1]
        self.pairs=np.array(axes)
        u,v=self.pairs.T
        self.prior=weights(self.left)[u]*weights(self.right)[v]
        self.prior/=self.prior.sum()
        self.prior=np.log(self.prior)
        self.cells=np.array([np.add.outer(np.array(self.left[i][0])*len(set(self.right[j][0])),
                                            self.right[j][0]).ravel() for i,j in axes],dtype=np.int16)
        self.base=np.arange(len(axes))[:,None]*16

    def graph(self,k,cut=False):
        # Restricted-growth codes for learned partitions. Rebuild using the actual cuts.
        nodes=[['input']]
        def add(*a):
            nodes.append(list(a))
            return len(nodes)-1
        def emit(side,idx,code,remove):
            part,recipe,_=side[idx]
            if not recipe:
                return add('constant',0)
            x=add('gather',0,code)
            route=add('constant',0)
            ids=np.zeros(16,dtype=int)
            lut=[0]*(2**len(recipe))
            for j,feature in enumerate(recipe):
                ids=ids*2+feature
                nextbit=add('gather',x,list(feature))
                if remove and j==len(recipe)-1:
                    nextbit=add('constant',0)
                route=add('combine',add('affine',route,2,0),nextbit)
            for h,c in zip(ids,part):
                lut[h]=c
            return add('gather',route,lut)
        i,j=self.pairs[k]
        first=bool(self.left[i][1])
        l=emit(self.left,i,[n//16 for n in range(256)],cut and first)
        r=emit(self.right,j,[n%16 for n in range(256)],cut and not first)
        out=add('combine',add('affine',l,len(set(self.right[j][0])),0),r)
        return Program(dict(nodes=nodes,initial=[],out=out))

    def start(self):
        return np.zeros((2,len(self.cells),16),dtype=np.int16)

    def update(self,state,x,y):
        state[y,np.arange(len(self.cells)),self.cells[:,x]]+=1

    def posterior(self,state):
        # Independent fair latent bit for each new cell with 1% observation error.
        logok,logerr=np.log(.99),np.log(.01)
        z,o=state
        l0=z*logok+o*logerr
        l1=o*logok+z*logerr
        mass=np.logaddexp(l0,l1)
        log=self.prior+(mass-np.log(2.)).sum(1)
        w=np.exp(log-log.max())
        return w/w.sum(),np.exp(l1-mass)

    def score(self,w,p,options,test):
        # Expected reduction of mean binary squared prediction error over the target IDs.
        # Cov(Yq,Yx)^2 / Var(Yx) is exact for a binary observation. Include uncertainty
        # inside each model as well as disagreement between models.
        rows=self.cells[:,options]
        goals=self.cells[:,test]
        at=np.arange(len(w))[:,None]
        a=p[at,rows]
        b=p[at,goals]
        mean=w@a
        cov=(a*w[:,None]).T@b-mean[:,None]*(w@b)
        # Two distinct inputs in the same cell have the same latent prediction.
        for j in range(len(test)):
            cov[:,j]+= (w*b[:,j]*(1-b[:,j]))@(rows==goals[:,j,None])
        prob=.01+.98*mean
        return (.98**2*(cov*cov).mean(1)/(prob*(1.-prob)))

    def choose(self,state,test):
        return self.select(*self.posterior(state),test)

    def select(self,w,p,test):
        preds=p[np.arange(len(w))[:,None],self.cells[:,test]]
        # Single graph whose refitted predictions maximize posterior goal accuracy.
        expected=(preds>=.5-1e-12)@(2*(w@preds)-1)
        best=np.flatnonzero(expected>=expected.max()-1e-10)
        return int(best[np.round(w[best],13).argmax()]),int(np.round(w,13).argmax()),w,p

def fit(program,x,y):
    ids=np.array(program.run(list(map(int,x))))
    z=np.bincount(ids,weights=2*np.asarray(y)-1,minlength=16)
    lookup=(z>=0).astype(int).tolist()
    graph=json.loads(program.dump())
    graph['nodes'].append(['gather',graph['out'],lookup])
    graph['out']=len(graph['nodes'])-1
    return Program(graph)

class Belief:
    """Exact streaming update. No access to earlier observation tokens."""
    def __init__(self,space):
        self.space=space
        self.log=space.prior.copy()
        self.prob=np.full((len(self.log),16),.5)
        self.balance=np.zeros_like(self.prob,dtype=np.int32)
        self.seen=np.zeros_like(self.prob,dtype=bool)
        self.n=0

    def fork(self):
        other=Belief(self.space)
        other.log,other.prob,other.seen=self.log.copy(),self.prob.copy(),self.seen.copy()
        other.balance=self.balance.copy()
        other.n=self.n
        return other

    def digest(self):
        import hashlib
        h=hashlib.sha256()
        for t in (self.space.cells,self.space.prior,self.log,self.prob,self.seen,self.balance,np.array([self.n])):
            h.update(t.tobytes())
        return h.hexdigest()

    def observe(self,x,y):
        a=np.arange(len(self.log)),self.space.cells[:,x]
        p=self.prob[a]
        good,bad=(.99,.01) if y else (.01,.99)
        ev=p*good+(1-p)*bad
        self.log+=np.log(ev)
        self.balance[a]+=2*int(y)-1
        self.prob[a]=np.exp(-np.logaddexp(0.,-np.log(99.)*self.balance[a]))
        self.seen[a]=True
        self.n+=1

    def current(self):
        w=np.exp(self.log-self.log.max())
        return w/w.sum(),self.prob

    def next(self,options,test):
        w,p=self.current()
        scores=self.space.score(w,p,options,test)
        j=int(scores.argmax())
        forecasts=p[np.arange(len(p)),self.space.cells[:,options[j]]]
        return int(options[j]),[float(scores[j]),float(w@forecasts),
                                float(w[forecasts<.5].sum()),float(w[forecasts>.5].sum())]

def blind_plan(root,options,test,n):
    """Use history and first eight labels. Maximize expected coverage, no further answers."""
    branch=root.fork()
    w,_=branch.current()
    cells=root.space.cells
    goals=cells[:,test]
    out=[]
    for _ in range(n):
        gain=np.zeros(len(options))
        for goal in goals.T:
            unseen=~branch.seen[np.arange(len(w)),goal]
            gain+=(unseen*w)@(cells[:,options]==goal[:,None])
        j=int(np.argmax(gain))
        x=int(options[j])
        branch.seen[np.arange(len(w)),cells[:,x]]=True
        out.append(x)
        options=np.delete(options,j)
    return out
