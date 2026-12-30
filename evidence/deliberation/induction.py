"""Fit the value of proposing each new edge by executing its downstream repairs."""
import numpy as np
from memory import D,B,X,apply,branch,size

def impurity(n,p):
    return p*(n-p)/np.maximum(1,n)

def split_features(x,y):
    # Label symmetry and column permutation equivariant. No raw field IDs.
    u=B[x].astype(float)
    n=len(x)
    p=float(y.sum())
    a=u.sum(axis=0)
    c=y@u
    d=u.T@u
    e=(u.T*y)@u
    residual=impurity(a,c)+impurity(n-a,p-c)
    left=impurity(a[None,:]-d,c[None,:]-e)+impurity(n-a[:,None]-a[None,:]+d,p-c[:,None]-c[None,:]+e)
    right=impurity(d,e)+impurity(a[:,None]-d,c[:,None]-e)
    future=left.min(1)+right.min(1)
    gap=(np.abs(c/np.maximum(a,1)-(p-c)/np.maximum(n-a,1)))
    return np.column_stack((np.full(D,np.log(n)),np.full(D,impurity(n,p)/n),
        np.minimum(a,n-a)/n,gap,impurity(n,p)-residual,(impurity(n,p)-residual)/n,
        (residual-future)/n,future/n,(left+right).min(1)/n,
        np.maximum(left.min(1),right.min(1))/n,
        (left+right).std(1)/n,(residual==0).astype(float),
        (future==0).astype(float),np.minimum(impurity(a,c),impurity(n-a,p-c))/n))

def train(x,y,seed):
    # bounded random-feature ridge regression, deterministic practice given seed
    rng=np.random.default_rng(seed)
    x=np.asarray(x)
    mu=x.mean(0)
    sd=x.std(0).clip(.001)
    k=rng.normal(size=(x.shape[1],80))/np.sqrt(x.shape[1])
    h=rng.normal(size=80)
    u=(x-mu)/sd
    z=np.column_stack((np.ones(len(u)),u,np.tanh(u@k+h)))
    v=np.linalg.solve(z.T@z+3*np.eye(z.shape[1]),z.T@y)
    return [mu,sd,k,h,v]

def predict(model,x):
    mu,sd,k,h,v=model
    u=(x-mu)/sd
    return np.column_stack((np.ones(len(u)),u,np.tanh(u@k+h)))@v

def induce(x,y,model=None,rng=None,depth=8,ledger=None,forced=None):
    if len(y)==0:
        return 0
    p=int(y.sum())
    if not depth or p in (0,len(y)):
        return int(p*2>len(y))
    a=B[x]
    n=a.sum(0)
    legal=(n>0)&(n<len(y))
    if ledger is not None:
        ledger['split_trials']+=D
        ledger['illegal']+=int((~legal).sum())
    if not np.any(legal):
        return int(p*2>len(y))
    if forced is not None:
        j=forced
    else:
        if model is None:
            c=y.astype(float)@a
            score=-(impurity(n,c)+impurity(len(y)-n,p-c))/len(y)
        elif isinstance(model,str):
            score=np.zeros(D)
        else:
            score=predict(model,split_features(x,y))
        if rng is not None:
            score+=rng.gumbel(size=D)*.035
        j=int(np.argmax(np.where(legal,score,-np.inf)))
    mask=a[:,j]==1
    def child(m):
        return induce(x[m],y[m],model,rng,depth-1,ledger)
    return branch(j,child(~mask),child(mask))

def repair(t,x,y,model,ledger,depth=8):
    if isinstance(t,int) or not depth:
        if isinstance(t,int) and (y==t).all():
            return t
        return induce(x,y,model,depth=depth,ledger=ledger)
    j,l,r=t
    k=B[x,j]==1
    if not len(y):
        return t
    if y.min()==y.max():
        return int(y[0])
    return branch(j,repair(l,x[~k],y[~k],model,ledger,depth-1),
                  repair(r,x[k],y[k],model,ledger,depth-1))

def lesson(rng):
    # Generate an independent practice concept from stochastic nested tests.
    # Only use interactions with it to supply a reward.
    def grow(cols,d):
        if d==0 or (d<=3 and rng.random()<.39):
            return int(rng.integers(2))
        i=cols[0]
        return branch(i,grow(rng.permutation(cols[1:]),d-1),grow(rng.permutation(cols[1:]),d-1))
    while True:
        t=grow(rng.permutation(D),int(rng.integers(3,6)))
        if size(t):
            z=apply(t,X)
            return z^z[0]

def practice(rng,count):
    f=[]
    targets=[]
    for _ in range(count):
        z=lesson(rng)
        x=rng.choice(X,int(rng.integers(6,62)),replace=False)
        y=z[x]
        if y.min()==y.max():
            continue
        q=np.setdiff1d(X,x)
        feats=split_features(x,y)
        ids=np.flatnonzero((B[x].min(0)!=B[x].max(0)))
        vals=[]
        for j in ids:
            t=induce(x,y,forced=j)
            vals.append(float((apply(t,q)==z[q]).mean()))
        targets.extend(vals-np.mean(vals))
        f.extend(feats[ids])
    return train(f,np.asarray(targets),283),len(f)

def proposals(x,y,old,model,rng,ledger,mode='learn'):
    """Retain satisfiable derivations, repair failed branches and force unseen rivals.
    An exact duplicate never increases an explanation's weight.
    """
    candidates={0:None}
    if mode=='learn':
        for t in old:
            candidates[repair(t,x,y,model,ledger)]=None
    for i in range(12):
        scorer=None if i==0 or mode=='cart' else 'rand' if mode=='random' else model
        t=induce(x,y,scorer,None if i<2 and mode!='random' else rng,ledger=ledger)
        candidates[t]=None
    # A new address can challenge an apparently perfect single store.
    for j in range(D):
        for side in range(2):
            seen=B[x,j]==side
            if not seen.any() and (y==0).all():
                candidates[branch(j,1-side,side)]=None
    # Also try replacing the root, even if every incumbent agreed.
    for j in np.flatnonzero(B[x].min(0)!=B[x].max(0)):
        candidates[induce(x,y,model if mode=='learn' else None,forced=j,ledger=ledger)]=None
    return list(candidates)

def posterior(pool,x,y):
    ts=list(dict.fromkeys(pool))
    errs=np.array([(apply(t,x)!=y).sum() for t in ts])
    lens=np.array(list(map(size,ts)))
    # Keep and finite noise likelihood are retained. Deployment is one graph.
    score=errs*4.+lens*.55
    order=np.argsort(score,kind='stable')
    p=np.exp(-(score[order]-score.min()))
    return [ts[i] for i in order],p/p.sum()

def decide(ts,p):
    # minimum expected disagreement under a uniform anonymous input prior
    a=np.array([apply(t,X) for t in ts],float)
    mean=p@a
    regret=a@(1.-2*mean)/len(X)
    return ts[int(np.argmin(regret+.001*np.array(list(map(size,ts)))))],a
