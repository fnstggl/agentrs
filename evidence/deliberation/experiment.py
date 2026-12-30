"""Learn to buy a stream by predicting the downstream gain of a fresh hypothesis."""
from itertools import combinations
from collections import Counter
import numpy as np
from memory import X,B,D,apply,branch,execute,Evidence,fit,compile_vm
from induction import proposals,posterior,decide,induce,train,predict,lesson

def challenge(x,t,rng):
    # Synthesize an executable exception on a small conjunction disjoint from training.
    # This is independent of the current population's confidence.
    cols=rng.permutation(D)
    for depth in range(1,5):
        for js in combinations(cols,depth):
            weights=1<<np.arange(depth)
            used=B[x][:,js]@weights
            if len(np.unique(used))<1<<depth:
                q=int(np.flatnonzero(np.bincount(used,minlength=1<<depth)==0)[0])
                point=sum(((q>>i)&1)<<int(j) for i,j in enumerate(js))
                new=1-int(apply(t,np.array([point]))[0])
                for i,j in enumerate(js):
                    new=branch(j,t,new) if q&(1<<i) else branch(j,new,t)
                return new
    return t

def assemble(x,y,old,model,rng,ledger,mode):
    ts,p=posterior(proposals(x,y,old,model,rng,ledger,mode),x,y)
    best,a=decide(ts,p)
    # Pre-register challenges as hypotheses before observing the response.
    rivals=[challenge(x,best,rng) for _ in range(4)]
    ts,p=posterior(ts+rivals,x,y)
    ledger['considered']+=len(ts)
    return ts,p,best,np.array([apply(t,X) for t in ts])

def offers(x,table,rng):
    # Create controlled one-coordinate changes and random settings.
    # Blind and severed policies get the same generator with no rival-directed changes.
    available=np.ones(len(X),bool)
    available[x]=False
    menu=[]
    for i in range(12):
        if i<4:
            v=rng.choice(X[available],7,replace=False)
        elif i<8:
            q=int(rng.choice(X[available]))
            v=np.r_[q,q^(1<<rng.choice(D,6,replace=False))]
        else:
            u=int(rng.integers(len(table)))
            j=int(rng.integers(len(table)))
            diff=X[(table[u]!=table[j])&available]
            v=rng.choice(diff if len(diff)>=7 else X[available],7,replace=False)
        menu.append([0]+v.tolist())
    return np.array(menu)

def encode(body,menu,table,p,x,sign):
    # Each forecast is a vector over *actual* observed readouts.
    replies=sign*execute(body,table[:,menu].reshape(-1,menu.shape[1])).reshape(len(p),len(menu),-1)
    clash=[]
    for i in range(len(menu)):
        counts=Counter()
        for k,r in enumerate(replies[:,i]):
            counts[tuple(r)]+=p[k]
        s=np.array(list(counts.values()))
        clash.append([1.-s@s,1.-s.max(),np.log(len(s)),float(-s@np.log(s))])
    clash=np.array(clash)
    novel=(~np.isin(menu[:,1:],x)).mean(1)
    fields=B[menu[:,1:]].mean(1)
    dist=(B[menu[:,1:],None,:]!=B[x]).sum(-1).min(-1)
    blind=np.column_stack((novel,dist.mean(1),dist.min(1),dist.max(1),
        (fields*(1-fields)).mean(1),np.full(len(menu),len(x))))
    return np.column_stack((blind,clash)),replies

def teacher(model,rng,n):
    # A practice transaction rewards the accuracy of a rebuilt representation
    # on untouched states after actually observing that transaction.
    features=[]
    targets=[]
    ledger=Counter()
    for i in range(n):
        z=lesson(rng)
        x=np.r_[0,rng.choice(X[1:],7*(i%8),replace=False)]
        y=z[x]
        ts,p,best,table=assemble(x,y,[],model,rng,ledger,'learn')
        body=(('x','s'),('s+x','s+x'))[int(rng.integers(2))]
        menu=offers(x,table,rng)
        f,_=encode(body,menu,table,p,x,1)
        unseen=np.setdiff1d(X,np.r_[x,menu.ravel()])
        before=(apply(best,unseen)==z[unseen]).mean()
        vs=[]
        for w in menu:
            u=np.union1d(x,w)
            new=induce(u,z[u],model,ledger=ledger)
            vs.append((apply(new,unseen)==z[unseen]).mean()-before)
        features.extend(f)
        targets.extend(vs)
    a=np.array(features)
    return train(a,targets,901),train(a[:,:6],targets,901),dict(ledger)

class Learner:
    def __init__(self,start,weights,seed,mode='live'):
        self.obs=Evidence(start)
        self.weights=weights
        self.rng=np.random.default_rng(seed)
        self.blindrng=np.random.default_rng(seed+3406)
        self.ledger=Counter()
        self.mode=mode
        self.old=[]
        self.events=[]
        self.cache=None
    def think(self):
        if self.cache is None:
            x,y=self.obs.labels()
            method=self.mode if self.mode in ('cart','random') else 'learn'
            self.cache=assemble(x,y,self.old,self.weights[0],self.rng,self.ledger,method)
        return self.cache
    def ask(self,fee=.005):
        ts,p,best,a=self.think()
        x,y=self.obs.labels()
        blind=self.mode in ('blind','cut')
        # Hold offers fixed in the path ablation, including their design.
        if self.mode=='blind':
            x=np.unique([q for w,v in self.obs.tape for q in w])
            menu=offers(x,np.zeros((1,len(X)),int),self.blindrng)
        else:
            menu=offers(x,a,self.rng)
        f,r=encode(self.obs.body,menu,a,p,x,self.obs.sign)
        if self.mode=='cut':
            f[:,6:]=0
        if self.mode=='blind':
            gain=predict(self.weights[2],f[:,:6])
        elif self.mode=='vote':
            gain=f[:,6]
        else:
            gain=predict(self.weights[1],f)
        i=int(gain.argmax())
        self.ledger['forecasts']+=r.shape[0]*r.shape[1]
        return dict(menu=menu.tolist(),pred=r[:,i].tolist(),values=gain.tolist(),
                    p=p.tolist(),chosen=i,price=fee,stop=bool(gain[i]<=fee),
                    incumbent=best,graphs=ts)
    def accept(self,event,w,y):
        ts,p,best,a=self.think()
        self.old=ts[:6]
        self.obs.observe(w,y)
        self.cache=None
        self.events.append((event,w,y))
    def export(self):
        _,_,t,_=self.think()
        w,y=zip(*self.obs.tape)
        a=apply(t,np.array(w))
        return t,compile_vm(self.obs.body,t,fit(self.obs.body,a,y))
