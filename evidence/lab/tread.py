"""Learn loop equivalences from command experiments. No access to world code."""
from itertools import product
from collections import Counter
from math import comb
import numpy as np
from .graph import check


def calibrate(ask,rng):
    """Check reorderability and estimate a common command period from resets."""
    sample=[tuple(map(int,rng.integers(4,size=9))) for _ in range(32)]
    old=[ask(w) for w in sample]
    for w,y in zip(sample,old):
        check(ask(tuple(map(int,rng.permutation(w))))==y)
    for k in range(1,7):
        if all(ask(w+(a,)*k)==y for a in range(4) for w,y in zip(sample,old)):
            return k
    raise ValueError('period beyond limit')


class Words:
    def __init__(self,k):
        check(2<=k<=5)
        self.k=k
        self.coords=np.array(list(product(range(k),repeat=4)))
        self.words=[tuple(j for j,n in enumerate(x) for _ in range(n)) for x in self.coords]
        self.n=len(self.words)
        powers=k**np.arange(3,-1,-1)
        self.plus=((self.coords[:,None,:]+self.coords[None,:,:])%k)@powers
        self.minus=((-self.coords)%k)@powers
        self.next=self.plus[:,powers]
        self.diffs=self.plus[:,self.minus]
    def learn(self,ask):
        labels=np.array([ask(w) for w in self.words])
        loops=np.flatnonzero((labels[self.plus]==labels).all(axis=1))
        return tuple(map(int,loops)),labels
    def tables(self,loops):
        # quotient by the observed null translations. State names are arbitrary.
        dest=np.empty((len(loops),self.n),dtype=np.int32)
        for j,row in enumerate(loops):
            representative=self.plus[:,row].min(axis=1)
            dest[j]=np.unique(representative,return_inverse=True)[1]
        return dest
    def closure(self,typical):
        # Grow sets of null operations one generator at a time. Retain
        # actual subgroup type by matching observed element orders.
        cyclic=np.zeros((self.n,self.k),dtype=int)
        for i in range(1,self.k):
            cyclic[:,i]=self.plus[cyclic[:,i-1],np.arange(self.n)]
        order=np.array([len(set(c)) for c in cyclic])
        atoms=sorted({tuple(sorted(set(map(int,c)))) for c in cyclic
                      if len(set(c))==self.k})
        check(len(typical)==self.k**2)
        wanted=sorted(order[list(typical)])
        seen=set()
        trials=0
        for i,a in enumerate(atoms):
            for b in atoms[:i]:
                trials+=1
                v=self.plus[np.ix_(a,b)].ravel()
                if len(set(v))==len(typical) and sorted(order[v])==wanted:
                    seen.add(tuple(map(int,np.sort(v))))
        return sorted(seen),trials
    def table(self,assignment):
        # Emit a single transition graph. Validate congruence for every state.
        states,first=np.unique(assignment,return_index=True)
        check(np.array_equal(states,np.arange(len(states))) and assignment[0]==0)
        graph=assignment[self.next[first]]
        check(np.array_equal(graph[assignment],assignment[self.next]))
        return graph.tolist()


class Bank:
    def __init__(self,words,experience):
        self.w=words
        groups=[x[0] for x in experience]
        self.keys,self.attempts=words.closure(groups[0])
        self.maps=words.tables(self.keys)
        self.ids=np.arange(len(self.keys))
        self.states=words.n//len(groups[0])
        self.tally=Counter(groups)
        self.library=np.array([self.keys.index(k) for k in self.tally])
        self.mass=np.array([self.tally[k] for k in self.keys],float)
        self.mass=self.mass/self.mass.sum()
        self.anchor=int(self.mass.argmax())
        self.positive=int(round(np.mean([np.mean(y) for _,y in experience])*self.states))
        self.like=np.array([[comb(self.states-i-j,self.positive-i)
                             if i<=self.positive and j<=self.states-self.positive else 0
                            for i in range(self.states+1)] for j in range(self.states+1)],float)
        self.prior=.5*self.mass+.5/len(self.ids)
        self.null=np.zeros_like(self.maps,dtype=bool)
        for i,k in enumerate(self.keys):
            self.null[i,list(k)]=True


class Belief:
    def __init__(self,bank):
        self.b=bank
        self.rows=[]
        self.ids=bank.ids.copy()
        self.obs=np.full((len(self.ids),bank.states),-1,np.int8)
        self.work=0
    def add(self,x,y):
        check(y in (0,1) and 0<=x<self.b.w.n)
        self.rows.append((int(x),int(y)))
        i=np.arange(len(self.ids))
        self.work+=len(i)
        s=self.b.maps[self.ids,x]
        prior=self.obs[i,s]
        self.obs[i,s]=y
        n=(self.obs==0).sum(1)
        p=(self.obs==1).sum(1)
        ok=((prior==-1)|(prior==y))&(self.b.like[n,p]>0)
        self.ids=self.ids[ok]
        self.obs=self.obs[ok]
        check(len(self.ids)>0)
    def distribution(self,flat=False):
        n=(self.obs==0).sum(1)
        p=(self.obs==1).sum(1)
        mass=self.b.like[n,p]
        if not flat:
            mass=mass*self.b.prior[self.ids]
        return mass/mass.sum()
    def panel(self):
        p=self.distribution()
        state=self.b.maps[self.ids]
        c=self.obs[np.arange(len(self.ids))[:,None],state]
        remain=self.b.positive-(self.obs==1).sum(1)
        rate=remain/np.maximum(1,(self.obs<0).sum(1))
        return p,c,np.where(c<0,rate[:,None],c)
    def buy(self):
        # Expected information about the graph, plus a credit for filling
        # a missing readout cell. Each eligible command sequence costs one reset.
        p,c,f=self.panel()
        mean=p@f
        def entropy(t):
            u=t.clip(1e-12,1-1e-12)
            return -u*np.log2(u)-(1-u)*np.log2(1-u)
        score=entropy(mean)-p@entropy(f)+.25*(p@(c<0))
        score[[i for i,_ in self.rows]]=-np.inf
        chosen=int(score.argmax())
        return chosen,dict(count=len(p),mean=float(mean[chosen]),
                           gain=float(score[chosen]),votes=[float(p[c[:,chosen]==j].sum())
                                                           for j in (-1,0,1)])


def counts(maps,x,y):
    r=32*np.arange(len(maps))[:,None]
    idx=(r+maps[:,x]).ravel()
    weights=np.broadcast_to(2*y-1,(len(maps),len(x))).ravel()
    return np.bincount(idx,weights=weights,minlength=len(maps)*32).reshape(-1,32)


def posterior_from_zero(b,rows):
    # A direct batch restart rules out any null displacement connecting
    # opposite responses. It never has to repeat the buyer's decisions.
    xy=np.array(rows)
    diff=np.unique(b.w.diffs[np.ix_(xy[xy[:,1]==1,0],xy[xy[:,1]==0,0])])
    ids=np.flatnonzero(~b.null[:,diff].any(axis=1))
    t=Belief(b)
    t.work=len(b.ids)*len(diff)+len(rows)*len(ids)
    t.rows=list(rows)
    d=counts(b.maps[ids],xy[:,0],xy[:,1])[:,:b.states]
    ok=b.like[(d<0).sum(1),(d>0).sum(1)]>0
    t.ids=ids[ok]
    t.obs=np.where(d==0,-1,d>0).astype(np.int8)[ok]
    check(len(t.ids)>0)
    return t


def propose(t):
    # A shared loop is safe for either explanation. Intersect every pair
    # of surviving kernels and make a new quotient if the state budget permits.
    b=t.b
    support=b.null[t.ids].astype(np.int16)
    match=support@support.T
    i,j=np.where(np.triu(match*b.states>=b.w.n*b.states//32,1))
    seen={}
    for a,c in zip(t.ids[i],t.ids[j]):
        k=tuple(map(int,np.flatnonzero(b.null[a]&b.null[c])))
        seen.setdefault(k,[int(a),int(c)])
    keys=[b.keys[j] for j in t.ids]+list(seen)
    maps=np.concatenate([b.maps[t.ids],b.w.tables(list(seen))])
    return keys,maps,list(seen.values()),len(i)


def panel(t):
    keys,maps,parents,joins=propose(t)
    b=t.b
    p,_,f=t.panel()
    x,y=np.array(t.rows).T
    d=counts(maps,x,y)
    pred=(np.take_along_axis(d,maps,axis=1)>0).astype(np.int8)
    # Fit features use purchased rows and predictive distributions only.
    mean=p@f
    now=.5+(pred-.5)@(2*mean-1)/len(mean)
    n=len(t.ids)
    flat=t.distribution(True)
    occ=(d!=0).sum(1)
    size=maps.max(1)+1
    null=maps==0
    agree=(null@(p@b.null[t.ids]))/null.sum(1)
    uniform=(null@(flat@b.null[t.ids]))/null.sum(1)
    share=np.r_[p,np.zeros(len(parents))]
    flatnow=.5+(pred-.5)@(2*(flat@f)-1)/len(mean)
    features=np.stack([now,flatnow,share,agree,uniform,occ/size,occ/32,
                       (d>0).sum(1)/size,1/size*16,agree*occ/size,
                       now*agree,now*occ/size],1)
    return dict(keys=keys,maps=maps,parents=parents,attempts=n*(n-1)//2,
                accepted=joins,features=features,values=pred,posterior=p)


def fit(examples):
    # Per-job centering removes any payoff for predicting the difficulty
    # of a job instead of which representation works better inside it.
    design=[]
    value=[]
    for t,truth,more in examples:
        pool=panel(t)
        features=pool['features']
        maps=pool['maps']
        early=(pool['values']==truth).mean(1)
        x,y=np.array(t.rows+more).T
        d=counts(maps,x,y)
        late=((np.take_along_axis(d,maps,axis=1)>0)==truth).mean(1)
        target=(early+late)/2
        design.append((features-features.mean(0))/np.sqrt(len(target)))
        value.append((target-target.mean())/np.sqrt(len(target)))
    x,y=np.concatenate(design),np.concatenate(value)
    return np.linalg.solve(x.T@x+.01*np.eye(x.shape[1]),x.T@y)


def select(t,theta):
    pool=panel(t)
    scores=pool['features']@theta
    n=len(t.ids)
    winners=dict(learned=int(scores.argmax()),solo=int(scores[:n].argmax()),
                 expected=int(pool['features'][:,0].argmax()),modal=int(pool['posterior'].argmax()))
    g={tag:t.b.w.table(pool['maps'][i]) for tag,i in winners.items()}
    a=winners['learned']
    info=dict(candidates=n,tries=pool['attempts'],within=pool['accepted'],
              joins=len(pool['parents']),source=pool['parents'][a-n] if a>=n else [int(t.ids[a])],
              loops=list(pool['keys'][a]),states=len(g['learned']))
    return g,info,pool


def library(b,rows):
    # Full empirical error minimization among all historical graphs.
    x,y=np.array(rows).T
    d=counts(b.archive,x,y)
    loss=(len(rows)-abs(d).sum(1))/2
    return b.w.table(b.archive[loss.argmin()])


def sever(g,rows):
    # Redirect the most-used non-self transition to its source.
    used=Counter()
    for word,_ in rows:
        node=0
        for u in word:
            if g[node][u]!=node:
                used[node,u]+=1
            node=g[node][u]
    i,a=used.most_common(1)[0][0]
    cut=[r.copy() for r in g]
    cut[i][a]=i
    back=[r.copy() for r in cut]
    back[i][a]=g[i][a]
    check(back==g and cut!=g)
    return cut,back,[i,a,g[i][a]]
