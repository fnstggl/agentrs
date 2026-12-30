"""Active structural reuse with a reliability prediction learned on training forks.
No sender weights, cached answers, experiment histories or target IDs at receiver.
"""
from itertools import permutations
from functools import lru_cache
import json,sys,time
from pathlib import Path
import numpy as np
from . import cold, freecold, host, relations
from .program import rebind, leaves, value, compile_graph, pos
from .discovery import Space, Network, cube, candidate, pick, train, practice
from .experiment import terminal,write
from .verify import execute

@lru_cache(None)
def possible(d,k):
    return np.array(list(permutations(range(d),k)),dtype=int)

class Archive:
    def __init__(self,t,interface):
        cols=sorted(set(leaves(t)))
        self.local=rebind(t,{j:i for i,j in enumerate(cols)})
        self.bind=possible(len(interface),len(cols))
        self.distance=(np.asarray(interface)[self.bind]!=cols).sum(1)
        self.k=len(cols)
        self.keys=np.zeros(len(self.bind),dtype=int)
        self.replies=0
        self.ops=0

    def predict(self,X,index):
        b=self.bind[index]
        self.ops+=len(X)*len(b)
        x=X[:,b].reshape(-1,self.k)
        return value(self.local,x).reshape(len(X),len(b))

    def hear(self,x,y):
        self.keys+=self.predict(np.asarray(x)[None,:],slice(None))[0]!=y
        self.replies+=1

    def survivors(self):
        err=np.minimum(self.keys,self.replies-self.keys)
        ok=np.flatnonzero(err==err.min())
        dist=self.distance[ok]
        return ok[dist==dist.min()],int(err.min()),ok

    def choose(self,X,ids,y):
        # Interaction design is supplied. Seek a counterexample to the best
        # supported mappings even when all terminal labels agree so far.
        good,err,all_ok=self.survivors()
        ordered=all_ok[np.argsort(self.distance[all_ok],kind='stable')]
        order=ordered[:96]
        z=self.predict(X,order)^(self.keys[order]>self.replies/2)
        weights=np.exp(-2.*self.distance[order])
        p=z@weights/weights.sum()
        single=np.abs((2.*X[ids]-1).T@(2.*np.array(y)-1))
        i=int(single.argmax())
        orient=np.mean(X[ids,i]==y)<.5
        base=X[:,i]^int(orient)
        # Prefer decisive splits. Use measured novelty to break ties.
        nov=(X[:,None]!=X[ids]).sum(2).min(1)/X.shape[1]
        u=p*(1-p)+.04*np.abs(p-base)+.005*nov
        u[ids]=-1
        j=int(u.argmax())
        return j,round(float(p[j]),8)

    def result(self,X,ids,y,base):
        q,err,all_ok=self.survivors()
        i=int(q[0])
        t=rebind(self.local,self.bind[i])
        anon=rebind(self.local,self.bind[int(all_ok[0])])
        yh=terminal(X,t,ids,y)
        by=terminal(X,base,ids,y)
        f=np.array([self.k, len(set(leaves(base))), err, self.distance[i],
                 np.log1p(len(q)),np.log1p(len(all_ok)),np.mean(yh!=by),
                 np.mean(yh!=yh[0]),np.mean(by!=by[0]),np.mean(yh[ids]!=y),
                 np.mean(by[ids]!=y),np.abs(np.mean(y)-.5)],float)
        return t,anon,f

def receive(X,first,read,t,perm,active,solver):
    a=Archive(t,perm)
    ids=list(first)
    y=[]
    for j in ids:
        obs=read(j)
        a.hear(X[j],obs)
        y.append(obs)
    schedule=np.random.default_rng(501).permutation(len(X))
    logs=[]
    while len(ids)<16:
        if active:
            j,p=a.choose(X,ids,y)
        else:
            j=next(int(i) for i in schedule if i not in ids)
            p=None
        logs.append((j,p,len(a.survivors()[0])))
        obs=read(j)
        a.hear(X[j],obs)
        ids.append(j)
        y.append(obs)
    base=solver(X[ids],y)
    wt,anon,F=a.result(X,ids,y,base)
    return ids,y,wt,base,anon,F,logs,a.ops

def trust(seed=1729,N=1100):
    # Realized benefit of accepting a fragment vs starting over, evaluated
    # after compilation on fresh training questions. Never expose source tags.
    X=cube(8)
    rng=np.random.default_rng(seed)
    fs,ts=[],[]
    for i in range(N):
        y,_,_=practice(rng)
        ix=rng.choice(len(X),32,False)
        donor=cold.solve(X[ix],y[ix],max_leaves=3)
        recipient=y.copy()
        for _ in range(int(rng.integers(4))):
            perm=np.arange(8)
            j,k=rng.choice(8,2,False)
            perm[j],perm[k]=k,j
            recipient=recipient[X[:,perm].astype(int)@(1<<np.arange(7,-1,-1))]
        if rng.integers(2):recipient=practice(rng)[0]
        recipient=recipient^int(rng.integers(2))
        first=list(map(int,1<<rng.permutation(8)))
        ids,bits,w,c,_,F,_,_=receive(X,first,lambda j:int(recipient[j]),donor,
                                      list(range(8)),i%2,cold.solve)
        q=rng.choice(np.setdiff1d(np.arange(len(X)),ids),32,False)
        gain=lambda t:np.mean(terminal(X,t,ids,bits)[q]==recipient[q])
        fs.append(F)
        ts.append(gain(w)-gain(c))
    fs,ts=np.stack(fs),np.array(ts)
    trained=Network(fs,ts,seed,epochs=50)
    shuffled=Network(fs,rng.permutation(ts),seed,epochs=50)
    return trained,shuffled,dict(tasks=N,interactions=N*80,gains=int((ts>0).sum()),
                          losses=int((ts<0).sum()),first=trained.curve[0],last=trained.curve[-1])

def donate(X,first,read,model,relation,*,legacy=False):
    s=Space(X)
    ids=list(first)
    y=[read(j) for j in first]
    artifacts={}
    for n in range(8,33):
        res=candidate(s,ids,y,model)
        if n in (16,32):
            artifacts[n]=relations.change(s,ids,y,res,relation)
        if n==32:break
        j,_=pick(s,res,ids,True,legacy=legacy)
        ids.append(j)
        y.append(read(j))
    return artifacts,ids,y

def alarm(Y):
    hist=[]
    def read(i):
        if i in hist or len(hist)>=32:raise ValueError('purchase')
        hist.append(i)
        return int(Y[i])
    return read

def score(X,Y,ids,y,trees):
    keep=np.ones(len(Y),bool)
    keep[ids]=False
    scores={}
    words=tuple(map(tuple,X.astype(int).tolist()))
    for name,t in trees.items():
        raw=compile_graph(t,X.shape[1])
        z=execute(raw,words)
        votes=np.bincount(z[ids],weights=2.*np.asarray(y)-1,minlength=2)
        pred=votes[z]>0
        if not np.array_equal(pred,terminal(X,t,ids,y)):
            raise ValueError('bad graph')
        scores[name]=int((pred==Y)[keep].sum())
    return scores

def cohort(seed,model,rel,gate):
    donors={}
    for kind in host.GROUPS['structural']:
        X,Y,first=host.episode(kind,seed)
        donors[kind]=donate(X,first,alarm(Y),model,rel,legacy=True)
    for k in host.KINDS:
        X,Y,first=host.episode(k,seed,recipient='fresh')
        for source,(a,prev,bits) in donors.items():
            for n,frag in a.items():
                for active in (False,True):
                    perm=host.permutation(seed)
                    ids,y,w,c,anon,F,log,cost=receive(X,first,alarm(Y),frag,perm,active,freecold.solve)
                    vals=[float(net(F[None,:])[0]) for net in gate]
                    trees=dict(fresh=c,accept=w,anonymous=anon,consistent=c if F[2] else w,
                               learned=w if vals[0]>0 else c,shuffled=w if vals[1]>0 else c)
                    yield dict(source=source,target=k,seed=seed,donor_cap=n,active=active,
                        donor=frag,donor_ids=prev[:n],donor_y=bits[:n],ids=ids,y=y,probes=log,
                        estimates=vals,tests=cost,features=F.tolist(),trees=trees,
                        scores=score(X,Y,ids,y,trees),units=16*12)
if __name__=='__main__':
    path=Path(sys.argv[1])
    path.mkdir(exist_ok=False)
    t=time.process_time()
    m,b=train()
    rel,_,receipt=relations.train_relation()
    gate,control,info=trust()
    t1=time.process_time()
    with (path/'units.jsonl').open('x') as f:
        for seed in range(300,332):
            for q in cohort(seed,m,rel,(gate,control)):
                f.write(json.dumps(q,separators=(',',':'))+'\n')
            f.flush()
    write(path/'runtime.json',dict(model=b,relation=receipt,gate=info,training=t1-t,study=time.process_time()-t1))
