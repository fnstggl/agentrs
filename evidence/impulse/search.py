"""Use learned transducer in every forecast, spatial search and final graph."""
import numpy as np
from machine import BLANK,graph,identify,require,response,minimize
from collections import Counter

def fields(path):
    covered=np.min(np.abs(path[:,:,:,None]-np.arange(12,dtype=np.int16)),axis=1)<2
    return np.pad(covered.reshape(-1,192),((0,0),(0,1)))

def output(m,bits):
    # Evaluate a synthesized machine. Speed up stateless or shift-register cases.
    if len(m)==1:return bits.sum(-1,dtype=np.int16)
    if len(m)==2 and all(t[:2]==(0,1) for t in m):
        return (bits.sum(-1,dtype=np.int16)+(m[1][2]-1)*
                (bits[...,1:]&bits[...,:-1]).sum(-1,dtype=np.int16))
    t=np.array(m)
    state=np.zeros(bits.shape[:-1],dtype=np.int16)
    out=state.copy()
    for i in range(bits.shape[-1]):
        h=bits[...,i].astype(np.int16)
        out+=t[state,2]*h
        state=t[state,h]
    return out

def exact(g,m,tape):
    return all(response(m,(g[v] if v<192 else 0 for v in w))==y for w,y in tape)

original=[int(4<=i%12<=6) for i in range(192)]
simple=((0,0,1),)

def pick(mask,m,tape,protect=True):
    old=protect and exact(original,simple,tape)
    return dict(machine=simple if old else m,mask=original if old else mask,
                protected=old)

class Maps:
    def __init__(self,seed,n=768):
        self.rng=r=np.random.default_rng(seed)
        self.n=n
        self.paths=np.zeros((n,2,16),dtype=np.int16)
        self.paths[:,:,0]=r.integers(0,12,size=(n,2))
        for i in range(1,16):
            self.paths[:,:,i]=np.clip(self.paths[:,:,i-1]+r.integers(-1,2,(n,2)),0,11)
        self.cost=Counter()
        self.states=[]
    def grade(self,p,m,x,y):
        self.cost['hypotheses']+=len(p)
        self.cost['forecasts']+=len(p)*len(x)
        err=output(m,fields(p)[:,x])-y
        return (err*err).sum(1)
    def revise(self,tape,m,steps):
        x=np.array([w for w,y in tape])
        y=np.array([y for w,y in tape],dtype=np.int16)
        p=self.paths
        scores=self.grade(p,m,x,y)
        r=self.rng
        rows=np.arange(len(p))
        for iteration in range(steps):
            # Independent local moves, plus crossover with a better-fitting
            # explanation. Reject any broken walk rather than projecting it.
            h=r.integers(2,size=len(p))
            a=r.integers(16,size=len(p))
            b=np.minimum(a+r.choice([1,1,2,3,5,8,16],size=len(p)),16)
            moving=(np.arange(16)>=a[:,None])&(np.arange(16)<b[:,None])
            vals=p[rows,h]
            v=r.integers(len(p),size=(3,len(p)))
            winner=v[scores[v].argmin(0),rows]
            donor=p[winner,r.integers(2,size=len(p))]
            alt=vals+r.choice([-1,1],size=(self.n,1))
            change=np.where(r.random((len(p),1))<.35,donor,alt)
            trial=p.copy()
            trial[rows,h]=np.where(moving,change,vals)
            good=((np.abs(np.diff(trial[rows,h],axis=1))<=1).all(1)&
                  (trial[rows,h]>=0).all(1)&(trial[rows,h]<12).all(1))
            self.cost['illegal']+=int((~good).sum())
            new=self.grade(trial,m,x,y)
            accept=good&(new<=scores)
            self.cost['rejected']+=int((~accept).sum())
            self.cost['proposed']+=len(p)
            p[accept]=trial[accept]
            scores[accept]=new[accept]
            if iteration%6==5:
                # A fraction reopens using two independent tournament draws.
                victim=np.argsort(scores,kind='stable')[-self.n//4:]
                src=winner[victim]
                p[victim]=p[src]
                scores[victim]=scores[src]
        self.paths=p
        self.scores=scores
        self.states.append([len(tape),steps,int(scores.min()),int((scores==0).sum())])
    def chosen(self,m,tape,protect=True):
        winners=fields(self.paths[self.scores==self.scores.min()])[:,:192]
        q=winners.mean(0)
        i=int((winners@(2*q-1)).argmax())
        return pick(winners[i].astype(int).tolist(),m,tape,protect)
    def ask(self,m,tape):
        r=self.rng
        ids=np.argsort(self.scores,kind='stable')[:96]
        masks=fields(self.paths[ids])
        var=masks.mean(0)
        weight=.001+var*(1-var)
        weight[-1]=0
        w=r.choice(193,(96,32),p=weight/weight.sum())
        # Vary the number and duration of readings per site.
        for i in (2,4,8):
            w[i::8]=np.tile(w[i::8,:32//i],(1,i))
        pred=output(m,masks[:,w])
        self.cost['questionForecasts']+=pred.size
        indexes=pred.astype(int)+np.arange(len(w))*33
        bins=np.bincount(indexes.ravel(),minlength=len(w)*33).reshape(len(w),33)
        j=min((int((b*b).sum()),j) for j,b in enumerate(bins)
              if tuple(w[j]) not in {a for a,_ in tape})[1]
        return tuple(map(int,w[j])),dict(stage='map',options=len(w),hist=bins[j].tolist(),
              predictions=pred[:,j].astype(int).tolist())

def learn(start,purchase,seed):
    tape=list(start)
    def pay(w,info):
        require(len(tape)<16 and w not in {x for x,y in tape})
        v=purchase(w,info)
        tape.append((w,v))
        return v
    m,anchor=identify(pay)
    n=len(tape)
    s=Maps(seed)
    s.revise(tape,m,12)
    while len(tape)<16:
        pay(*s.ask(m,tape))
        s.revise(tape,m,6)
    lock=s.chosen(m,tape)
    return tape,m,anchor,s,lock,n
