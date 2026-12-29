"""G2. Bounded incremental edits to the deployed transducer.
No generator, recorder or examination imports. Only observed trajectories cross in.
"""
from collections import Counter
from dataclasses import dataclass
from copy import deepcopy
from random import Random
import numpy as np
from .propose import apply
from .graph import check
from .agent import port
from .policy import investigate,STOP
from .run import digest

WIDTH=16
BATCH=128
STAGES=(2,2,2,2,2)


def pool(base):
    """All graphs reachable by redirecting one edge to an existing state."""
    t=np.asarray(base['graph'],np.int16)
    n=len(t)
    old=np.vstack([t,np.zeros(4,np.int16)])
    x=np.tile(old,(1+4*n*(n-1),1,1))
    i=1
    for r in range(n):
        for j in range(4):
            for v in range(n):
                if v!=old[r,j]:
                    x[i,r,j]=v
                    i+=1
    return x


def build(base,t):
    """Serialize actual edits back to D03 syntax. May append one new state."""
    n=len(base['graph'])
    check(len(t) in (n,n+1))
    events=[]
    for s in range(n):
        for j,v in enumerate(t[s]):
            if v!=base['graph'][s][j]:
                if v==n and not any(u[0]=='state' for u in events):
                    events.insert(0,['state',s,j,0,*t[n],'end'])
                else:
                    events.append(['edge',s,j,v,'end'])
    return events


def replay(base,events):
    c=deepcopy(base)
    for tokens in events:
        c=apply(c,tokens)
    return c['graph']


@dataclass
class Scores:
    t:np.ndarray
    labels:np.ndarray
    err:np.ndarray
    feat:np.ndarray
    residual:np.ndarray
    def subset(self,i):
        return Scores(*(x[i] for x in (self.t,self.labels,self.err,self.feat,self.residual)))


def paths(t,w):
    states=np.zeros((len(t),len(w),w.shape[1]+1),np.int16)
    ids=np.arange(len(t))[:,None]
    for j in range(w.shape[1]):
        states[:,:,j+1]=t[ids,states[:,:,j],w[:,j]]
    return states


def fit(t,records,base,bill):
    """Score on observations only. Charge all proposals. Pad to 16x7 for equal
    state traversals, masking unobserved slots from every score."""
    check(0<len(records)<=16)
    k,n=len(t),len(t[0])
    w=np.zeros((16,6),np.int16)
    y=np.full((16,7),-1,np.int16)
    for i,(word,obs) in enumerate(records):
        check(len(obs)==len(word)+1 and len(word)<=6)
        w[i,:len(word)]=word
        y[i,:len(obs)]=obs
    h=paths(t,w)
    levels=np.arange(k,dtype=np.int32)[:,None,None]
    active=(y>=0)
    pairs=(h+levels*n)*4+np.maximum(y,0)
    counts=np.bincount(pairs[:,active].ravel(),minlength=k*n*4).reshape(k,n,4)
    labels=counts.argmax(2)
    miss=(labels[levels,h]!=y)&active
    err=miss.sum((1,2))
    # For every mismatch record the transition which just fired, plus
    # the previous one. Edit either, without hidden state identifiers.
    links=h[:,:,:-1]*4+w
    previous=np.concatenate([links[:,:,:1],links[:,:,:-1]],axis=2)
    residual=np.stack([np.where(miss[:,:,1:],q,-1) for q in (links,previous)],axis=1)
    residual=residual.reshape(k,2,-1)
    used=counts.sum(2)
    changed=t[:,:-1]!=np.asarray(base['graph'])
    edges=changed.sum((1,2))
    extra=(t[:,:-1]==n-1).any((1,2))
    distinct=changed.any(2).sum(1)
    feature=np.column_stack([edges,extra,distinct,(used==1).sum(1), (used==0).sum(1),
                            (miss.any(2)).sum(1), (labels[:,:-1]!=base['labels']).sum(1)])
    bill.update(fits=k,traversals=k*96,observed_positions=int(k*active.sum()))
    return Scores(t,labels,err,feature,residual)


def predict(s,words,bill):
    h=paths(s.t,np.asarray(words,dtype=np.int16))
    bill.update(forecasts=len(words)*len(s.t),traversals=len(words)*len(s.t)*len(words[0]))
    return s.labels[np.arange(len(s.t))[:,None,None],h]


def unique_order(scores,prior=None):
    """One representative per transition table. Acquired evidence precedes
    predictive tie breaking. Include edit cost even without a learned prior."""
    cost=scores.feat[:,0]+1.5*scores.feat[:,1]
    if prior is not None:
        cost=cost+scores.feat@prior
    order=np.lexsort((np.arange(len(scores.t)),cost,scores.err))
    seen=set()
    for i in order:
        key=scores.t[i].tobytes()
        if key not in seen:
            seen.add(key)
            yield i


class Search:
    def __init__(self,base,seed,prior=None):
        self.base=deepcopy(base)
        self.prior=prior
        self.rng=np.random.default_rng(seed)
        self.library=pool(base)
        self.order=self.rng.permutation(np.arange(1,len(self.library)))
        self.bank=self.library[:1].copy()
        self.s=None
        self.bill=Counter()
        self.offset=0

    def children(self):
        rng=self.rng
        n=len(self.base['graph'])
        size=BATCH-len(self.bank)
        # At least one old incumbent, broad restart proposals, and local edits.
        p=(rng.random(size)**2*len(self.bank)).astype(int)
        t=self.bank[p].copy()
        active=(t[:,:n]==n).any((1,2))
        limit=n+active.astype(int)
        slot=(rng.random(size)*limit*4).astype(int)
        ix=np.arange(size)
        if self.s is not None:
            res=self.s.residual[p,(rng.random(size)<.35).astype(int)]
            loc=np.argmax(np.where(res>=0,rng.random(res.shape),-1),axis=1)
            selected=res[ix,loc]
            use=(selected>=0)&(rng.random(size)<.8)
            slot[use]=selected[use]
        source,button=divmod(slot,4)
        prev=t[ix,source,button]
        alternative=(prev+1+(rng.random(size)*(limit-1)).astype(int))%limit
        t[ix,source,button]=alternative
        # A new context initially inherits one continuation. Mutate one
        # outgoing link. Other links can change on subsequent rounds.
        add=ix[(~active)&(rng.random(size)<.29)]
        t[add,source[add],button[add]]=n
        t[add,n]=t[add,prev[add]]
        j=rng.integers(4,size=len(add))
        t[add,n,j]=(t[add,n,j]+1+rng.integers(n,size=len(add)))%(n+1)
        # Discard unreachable extra rows when the last incoming edge goes.
        t[~(t[:,:n]==n).any((1,2)),n]=0
        take=min(max(0,len(self.order)-self.offset),size//3)
        if take:
            t[:take]=self.library[self.order[self.offset:self.offset+take]]
            self.offset+=take
        return np.concatenate([self.bank,t])

    def update(self,records,rounds):
        for _ in range(rounds):
            batch=self.children()
            scores=fit(batch,records,self.base,self.bill)
            chosen=list(unique_order(scores,self.prior))[:WIDTH]
            self.s=scores.subset(chosen)
            self.bank=self.s.t
            self.bill.update(attempted=len(batch),accepted=len(chosen),rejected=len(batch)-len(chosen),rounds=1)
        return self

    def best(self):
        a=self.bank[0]
        n=len(a)-1
        t=a[:n+int((a[:n]==n).any())].tolist()
        check(replay(self.base,build(self.base,t))==t)
        return t


def proposals(seed,turn):
    """Generate a new batch of ordinary input sequences at each step."""
    # Take disjoint slices of the same shuffled word universe.
    ids=Random(seed).sample(range(4096),8*24)
    rngs=ids[turn*24:(turn+1)*24]
    return [tuple((j>>(2*i))&3 for i in range(6)) for j in rngs]


def features(group,view,a):
    return group[a[1][0]]


def plan(search,offers,est,fee=1,mask=False):
    # Joint forecast disagreement. Weight plausible alternatives, not
    # raw multiplicity of syntactically repeated graphs.
    s=search.s
    f=predict(s,offers,search.bill)
    if mask:
        f=np.repeat(f[:1],len(f),axis=0)
    mass=np.exp(-1.7*(s.err-s.err.min())-.6*s.feat[:,0]-.8*s.feat[:,1])
    mass/=mass.sum()
    # The full sequence matters since an observed trace includes all replies.
    agree=(f[:,None]==f[None,:])
    pair=mass[:,None]*mass[None,:]
    values=np.array([(pair[:,:,None]*x).sum((0,1)) for x in
                     (~agree.all(-1),~agree[:,:,:,-1],(~agree).mean(-1))]).T
    v=port(offers,fee)
    logits=investigate(est,values,v,features)
    action=max(logits,key=lambda a:(logits[a],a==STOP))
    j=None if action==STOP else action[1][0]
    return j,dict(scores=list(map(float,logits.values())),forecasts=digest(f.tolist()),
                  chosen_forecasts=None if j is None else f[:,j].tolist(),choice=j),values
