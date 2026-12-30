"""Retrain the decision to carry a learned fragment vs re-solve. No target task imports in training."""
import numpy as np
from itertools import permutations
import json,sys,time
from . import freecold
from .discovery import Network,cube
from .experiment import terminal
from .program import factor,rebind,leaves,value
from .reuse import Archive
from .transfer import ast

def train_unit(seed):
    rng=np.random.default_rng(seed)
    X=cube(10)
    k=int(rng.integers(2,5))
    # A random device on an unrelated compact port. Responses, no task programs.
    labels=rng.integers(2,size=(1<<k))
    tree=factor(labels,k)
    ports=rng.permutation(10)
    donor=rebind(tree,ports)
    wiring=ports.copy()
    for _ in range(int(rng.integers(4))):
        a,b=rng.integers(k),rng.integers(10)
        wiring[a],wiring[b]=wiring[b],wiring[a]
    # Positive pairs, near-misses and unrelated functions, without event traces.
    mode=rng.integers(4)
    obs=labels.copy()
    if mode==1:
        obs[rng.integers(len(labels))]^=1
    if mode==2: obs=rng.integers(2,size=len(labels))
    if mode==3: obs=X[:1<<k,int(rng.integers(10-k,10))]
    truth=obs[X[:,wiring[:k]]@(1<<np.arange(k))]^int(rng.integers(2))
    active=bool(rng.integers(2))
    n=int(rng.choice([8,16]))
    order=rng.permutation(len(X)).tolist()
    ids=[]
    y=[]
    a=Archive(donor,tuple(range(10)))
    singleton=(1<<rng.permutation(10)).tolist()
    for h in range(n):
        if n==16 and h<8:
            j=int(singleton[h])
        elif not active: j=next(i for i in order if i not in ids)
        elif not h: j=0
        else: j,_=a.choose(X,ids,y)
        ids.append(j)
        y.append(int(truth[j]))
        a.hear(X[j],y[-1])
    fresh=freecold.solve(X[ids],y)
    warm,_,features=a.result(X,ids,y,fresh)
    q=rng.choice(np.setdiff1d(np.arange(len(X)),ids),48,False)
    gain=lambda t:np.mean(terminal(X,t,ids,y)[q]==truth[q])
    return list(features)+[n/16,float(active)],gain(warm)-gain(fresh),len(labels)+n+len(q)

def retrain(N=1200):
    from multiprocessing import get_context
    with get_context('spawn').Pool(3) as pool:
        data=pool.map(train_unit,range(193341,193341+N),chunksize=12)
    F,T,c=map(np.asarray,zip(*data))
    model=Network(F,T,32,epochs=70)
    bad=Network(F,np.random.default_rng(33126).permutation(T),32,epochs=70)
    return model,bad,dict(tasks=N,purchases=int(c.sum()),width4=int((F[:,0]==4).sum()),
                       positive=int((T>0).sum()),negative=int((T<0).sum()))

def select(features,n,active,m):
    pred=float(m(np.array([features+[n/16,float(active)]]))[0])
    return 'accept' if pred>0 else 'fresh',pred

def score(m,b,a,n):
    key=['seed','source','target','donor_cap','active']
    out={k:a[k] for k in key}
    F=a['features']
    warm,v=select(F,n,a['active'],m)
    bad,_=select(F,n,a['active'],b)
    one=not F[2] and not (F[1]==1 and F[0]>1 and F[10]==0)
    out.update(n=n,estimate=v,learned=warm,shuffled=bad,
          veto=warm if F[2]==0 else 'fresh',single='accept' if one else 'fresh')
    return out
if __name__=='__main__':
    t=time.monotonic()
    model,bad,receipt=retrain()
    print(receipt,time.monotonic()-t,file=sys.stderr)
    for n,path in [(16,sys.argv[1]),(8,sys.argv[2])]:
        for row in map(json.loads,open(path)):
            print(json.dumps(score(model,bad,row,n)))
