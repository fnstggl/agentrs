"""Learn replacement equivalence from successful substitutions. Use that
relation to construct conjunctive fields. The target's pattern is never passed."""
import itertools
import numpy as np
from .graph import Program,check

def relation(experiences):
    # Positive substitution sets containing more than one but not every byte.
    # Intersect all observed sets containing a byte. No class count or size.
    support=np.ones((8,8),dtype=bool)
    counts=np.ones(3)
    for file,ask in experiences:
        y=ask(file)
        for i,b in enumerate(file):
            row=[ask(file[:i]+(x,)+file[i+1:])==y for x in range(8)]
            n=sum(row)
            if 1<n<8:
                support[b]&=row
            counts[0 if n==8 else 1 if n>1 else 2]+=1
    # Observed equivalence requires reciprocal positive evidence.
    return support & support.T,counts/counts.sum()

def universe(d):
    return np.array(list(itertools.product(range(3),repeat=d)),dtype=np.int8)

def change(group,start,word):
    return [0 if x==b else 1 if group[b,x] else 2 for b,x in zip(start,word)]

def accepts(graphs,moves):
    # A byte replacement of distance r is permitted by a field of strength j iff r+j<=2.
    return np.all(graphs[:,None,:]+moves[None,:,:]<=2,axis=-1)

def build(graph,start,group,head):
    # Each inferred field contributes a gated reject edge to a common accumulator.
    ops=[]
    def op(*v):
        ops.append(list(v))
        return len(ops)-1
    event=op('input')
    pos=op('read',0)
    bad=op('read',1)
    zero=op('constant',0)
    one=op('constant',1)
    op('write',0,op('combine',pos,one))
    delta=zero
    for i,g in enumerate(graph):
        if not g:
            continue
        table=[int(x!=start[i] and (g==2 or not group[start[i],x])) for x in range(8)]
        val=op('gather',event,table)
        delta=op('select',op('compare',pos,op('constant',i)),val,delta)
    op('write',1,op('combine',bad,delta))
    out=op('select',op('compare',bad,zero),op('constant',int(head[1])),op('constant',int(head[0])))
    return Program(dict(initial=[0,0],nodes=ops,out=out))

def refit(g,x,y):
    match=np.all(x+g<=2,axis=1)
    return [int(np.count_nonzero(y[match==v])*2>np.count_nonzero(match==v)) for v in (False,True)]

def proposals(rng,base,group,count):
    # Generate actual filenames and retain the distinct abstract interventions.
    seen=set()
    result=[]
    while len(result)<count:
        k=rng.choice((1,1,2,2,3,4))
        w=list(base)
        for j in rng.sample(range(len(w)),k):
            if rng.randrange(2):
                other=[i for i,b in enumerate(group[w[j]]) if b and i!=w[j]]
            else:
                other=[]
            w[j]=rng.choice(other or [v for v in range(8) if v!=w[j]])
        code=tuple(change(group,base,w))
        if code not in seen:
            seen.add(code)
            result.append(tuple(w))
    return result

class Bank:
    def __init__(self,base,group,prior,offers):
        self.base,self.group,self.prior=base,group,prior
        self.words=[base]+offers
        self.moves=np.array([change(group,base,w) for w in self.words],np.int8)
        self.G=universe(len(base))
        self.logp=np.log(prior)[self.G].sum(1)
        self.mask=accepts(self.G,self.moves)
        self.level=np.zeros(len(self.G),int)
        self.used=[]
        self.answers=[]
    def hear(self,j,label):
        check(j not in self.used)
        self.answers.append(label)
        self.used.append(j)
        self.level+=self.mask[:,j]!=(label==self.answers[0])
    def candidates(self):
        i=np.flatnonzero(self.level==self.level.min())
        # Posterior mass over the least conflicting models.
        p=np.exp(self.logp[i])
        return i,p/p.sum()
    def choose(self):
        i,_=self.candidates()
        return i[self.logp[i].argmax()]
    def info(self,options):
        i,w=self.candidates()
        H=self.mask[np.ix_(i,options)].astype(float)
        p=w@H
        g=self.G[i].astype(float)
        m=w@g
        # Posterior change of the individual field predictions.
        V=H.T@(g*w[:,None])-p[:,None]*m
        q=p*(1-p)
        reduction=(V**2).sum(1)/np.maximum(q,1.e-12)
        lead=H[w.argmax()]
        flip=abs(p-lead)
        split=np.minimum(p,1-p)
        peak=(w[:,None]*H).max(0)+(w[:,None]*(1-H)).max(0)-w.max()
        moves=self.moves[options]
        far=(moves==2).sum(1)
        near=(moves==1).sum(1)
        return np.column_stack((np.ones(len(p)),split,q,reduction,flip,peak,p,
                  far,near,far*near,split*near,split*far,reduction*split,peak*split,
                  split*w.max(),reduction*w.max(),split**2,reduction**2)),p
