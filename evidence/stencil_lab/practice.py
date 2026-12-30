"""Learn the probability a site matters from intervention outcomes only."""
from time import process_time_ns
import numpy as np
from lab.merge_writer import logits
from .fit import moments

def sparse(M):
    # Conventional sparse power baseline. Retain 23 nonnegative entries.
    b=np.ones(len(M))
    for _ in range(12):
        b=M@b
        b=np.maximum(0,b-np.partition(b,-24)[-24])
        b/=max(1e-12,np.linalg.norm(b))
    return b

def features(M,n):
    # Shared features, no absolute position. Group summaries at several
    # scales avoid committing to one assumed scale of the latent structure.
    Z=M*np.sqrt(n)
    ordered=np.sort(Z,axis=1)
    cols=[np.full(len(M),n/256),Z.sum(1),Z.std(1),Z.max(1),Z.min(1)]
    for s in (3,6,12,24):
        cols.extend([ordered[:,-s:].mean(1),ordered[:,s-1]])
    v,U=np.linalg.eigh(M)
    for b in (sparse(M),Z.sum(1),ordered[:,-10:].mean(1),abs(U[:,-1]),(U[:,-3:]**2).sum(1)):
        cols.append(b)
        for j in (10,20,40):
            near=np.argpartition(-b,j)[:j]
            q=Z[:,near]
            cols.extend([q.mean(1),q.std(1),np.sort(q,axis=1)[:,-4:].mean(1)])
    return np.array(cols).T.astype(np.float32)

def exercise(r):
    # A reset practice simulator. Neither the groups nor their assignments
    # are returned. Training targets are actual paired response changes.
    k=int(r.choice([2,3,3]))
    size=int(r.choice([3,5,7]))
    ids=r.choice(169,(k,size),replace=False)
    def measure(x):
        levels=x[:,ids].sum(2)>size//2
        return (levels==levels[:,0,None]).all(1).astype(np.uint8)
    n=int(r.choice([128,256,512]))
    X=r.integers(2,size=(n,169),dtype=np.uint8)
    Y=measure(X)
    base=r.integers(2,size=(12,169),dtype=np.uint8)
    changed=base[:,None,:]^np.eye(169,dtype=np.uint8)[None]
    result=measure(changed.reshape(-1,169)).reshape(len(base),169)
    target=(result!=measure(base)[:,None]).any(0).astype(float)
    return features(moments(X,Y),n),target,n+(169+1)*len(base)

def learn(seed,count=512):
    start=process_time_ns()
    rng=np.random.default_rng(seed)
    x,y,work=zip(*(exercise(rng) for _ in range(count)))
    X=np.stack(x)
    Y=np.stack(y).astype(np.float32)
    mu=X.mean((0,1));std=np.maximum(.0001,X.std((0,1)))
    d=X.shape[-1]
    w=[(rng.standard_normal((d,32))/d**.5).astype('f'),np.zeros(32,'f'),
       (rng.standard_normal(32)/32**.5).astype('f')]
    m=[np.zeros_like(p) for p in w]
    v=[np.zeros_like(p) for p in w]
    t=0; losses=[]
    for epoch in range(10):
        loss=0
        for ids in np.array_split(rng.permutation(count),count//16):
            t+=1
            z=((X[ids]-mu)/std).reshape(-1,d)
            true=Y[ids].ravel()
            h=np.tanh(z@w[0]+w[1])
            score=h@w[2]
            err=(1/(1+np.exp(-score))-true)/len(true)
            loss+=float(np.mean(np.logaddexp(0,score)-true*score))
            g=err[:,None]*w[2]*(1-h*h)
            for j,grad in enumerate([z.T@g,g.sum(0),h.T@err]):
                m[j]=.9*m[j]+.1*grad
                v[j]=.999*v[j]+.001*grad**2
                w[j]-=.006*m[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+.000001)
        losses.append(loss/(count//16))
    return (mu,std,*w),dict(seed=seed,tasks=count,labels=sum(work),cpu_ns=process_time_ns()-start,loss=losses)

def priority(X,y,net):
    return logits(features(moments(X,y),len(y)),net)

if __name__=='__main__':
    import json,sys
    from .texture import sample,device
    net,bill=learn(811)
    np.savez(sys.argv[1],**{'p'+str(i):v for i,v in enumerate(net)})
    print(json.dumps(bill),flush=True)
    for seed in range(1000,1008):
        X,y=sample(seed,'three',[0])
        real={i for g in device(seed,'three')[0] for i in g}
        for n in (128,256,512):
            pred=priority(X[:n],y[:n],net)
            base=sparse(moments(X[:n],y[:n]))
            print(json.dumps(dict(seed=seed,n=n,found=len(real&set(pred.argsort()[-15:])),
                                  conventional=len(real&set(base.argsort()[-15:])))))
