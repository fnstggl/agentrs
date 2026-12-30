"""Learn to generate nested integer programs by compressing two columns at a time.
Only generated practice expressions supply intermediate targets.
"""
from itertools import combinations
from functools import lru_cache
from collections import Counter
import numpy as np
from .graph import Program

@lru_cache(None)
def actions(n):
    return np.array([(i,j,k) for i,j in combinations(range(n),2) for k in range(4)],int).T.copy()

def apply(a,b,k):
    return np.choose(k,(a+b,np.maximum(a,b),np.minimum(a,b),abs(a-b)))

def evaluate(t,x):
    if isinstance(t,int):return x[...,t]
    return apply(evaluate(t[1],x),evaluate(t[2],x),t[0])

def inputs(ids):
    return (np.asarray(ids)[...,None]>>(2*np.arange(6)))%4

def canonical(k,a,b):
    return (int(k),*sorted((a,b),key=str))

def features(X,Y):
    """X [batch,active variables,n], Y [batch,n]. Each row scores a rewrite.
    Expose empirical residuals and moments. No task identity, tree or ancestry.
    """
    B,d,n=X.shape
    i,j,k=actions(d)
    a,b=X[:,i],X[:,j]
    z=apply(a,b,k[None,:,None])
    y=Y[:,None,:]
    rest=X.sum(1,keepdims=True)-a-b
    u=np.minimum(a,b)
    v=np.maximum(a,b)
    cols=[np.broadcast_to(k==q,(B,len(i))) for q in range(4)]
    def mean(x):return x.mean(-1)
    def dot(x,w):return mean(x*w)
    def center(x):return x-mean(x)[...,None]
    def rms(x):return np.sqrt(dot(x,x)+.001)
    def norm(x):return x/rms(x)[...,None]
    def stats(x):
        c=center(x)
        cols.extend([mean(x),rms(c),x.min(-1),x.max(-1)])
    def rel(x,t):
        xc,tc=center(x),center(t)
        cols.extend([mean(abs(x-t)),rms(xc-tc),dot(norm(xc),norm(tc)),mean(x==t),mean(x<=t)])
    for x in [u,v,z,rest]:stats(x)
    for x in [u,v,z,rest,z+rest,abs(z-rest),np.maximum(z,rest),np.minimum(z,rest)]:
        rel(x,y)
    for x in [y-z,abs(y-z),z-rest]:
        stats(x)
    # One candidate substitutes for two observed columns. How much
    # conditional dependence on the displaced values is left?
    for x in [u,v,rest]:
        rel(y-z,x)
    cols.extend([np.broadcast_to(mean(y),(B,len(i))),np.broadcast_to(rms(center(y)),(B,len(i)))])
    return np.stack(cols,axis=-1).astype(np.float32),z

def lessons(rng,d,B,n):
    # Write a random program on a random subset. Any sibling pair can
    # be built first. No teacher or host is consulted.
    X=rng.integers(0,4,(B,d,n)).astype(np.float32)
    A=actions(d)
    Y=np.empty((B,n),np.float32)
    gold=np.zeros((B,A.shape[1]),np.float32)
    for r in range(B):
        m=int(rng.integers(2,d+1))
        current=[(int(i),X[r,i]) for i in rng.permutation(d)[:m]]
        while len(current)>1:
            a,v=current.pop(int(rng.integers(len(current))))
            b,w=current.pop(int(rng.integers(len(current))))
            k=int(rng.integers(4))
            if a is not None and b is not None:
                gold[r]=(gold[r]+((A[0]==min(a,b))&(A[1]==max(a,b))&(A[2]==k)))
            z=(v+w,np.maximum(v,w),np.minimum(v,w),abs(v-w))[k]
            current.append((None,z))
        Y[r]=current[0][1]
    return features(X,Y)[0],gold/gold.sum(1,keepdims=True)

def train(seed,steps=180,B=48):
    rng=np.random.default_rng(seed)
    sample=np.concatenate([lessons(rng,d,B,16)[0].reshape(-1,89) for d in (3,4,5)])
    mu,sd=sample.mean(0),np.maximum(.1,sample.std(0))
    W=(rng.standard_normal((len(mu),48))/np.sqrt(len(mu))).astype(np.float32)
    p=[W,np.zeros(48,np.float32),rng.normal(0,.08,48).astype(np.float32)]
    m=[np.zeros_like(v) for v in p]
    v=[np.zeros_like(a) for a in p]
    losses=[]
    for step in range(1,steps+1):
        d=int(rng.integers(2,6))
        F,Y=lessons(rng,d,B,int(rng.choice([8,12,16,32])))
        x=((F-mu)/sd).reshape(-1,len(mu))
        h=np.tanh(x@p[0]+p[1])
        q=(h@p[2]).reshape(Y.shape)
        dist=np.exp(q-q.max(1,keepdims=True))
        dist/=dist.sum(1,keepdims=True)
        losses.append(float(-(Y*np.log(dist+1e-20)).sum(1).mean()))
        err=(dist-Y).ravel()/B
        g=err[:,None]*p[2]*(1-h*h)
        for j,grad in enumerate([x.T@g,g.sum(0),h.T@err]):
            m[j]=.9*m[j]+.1*grad
            v[j]=.999*v[j]+.001*grad**2
            p[j]-=.004*m[j]/(1-.9**step)/(np.sqrt(v[j]/(1-.999**step))+.000001)
    return (mu,sd,*p),losses

def logits(F,net):
    mu,sd,w,b,r=net
    return np.tanh(((F-mu)/sd)@w+b)@r

def emit(t,cut=False):
    nodes=[['input'],['constant',0]]
    def add(*node):
        nodes.append(list(node))
        return len(nodes)-1
    def compile(e):
        if isinstance(e,int):
            return add('gather',0,inputs(np.arange(4096))[:,e].tolist())
        k,l,r=e
        a,b=compile(l),compile(r)
        if cut and e is t:
            a=1
        if k==0:return add('combine',a,b)
        j=add('combine',add('affine',a,19,0),b)
        return add('gather',j,[int((0,max(x,y),min(x,y),abs(x-y))[k]) for x in range(19) for y in range(19)])
    out=compile(t)
    return Program(dict(initial=[],nodes=nodes,out=out)).dump()

def proposals(X,Y,net,width,bill,rule='learned'):
    """One beam state is a forest, one action writes a new internal node.
    Build every arity and keep the emitted subgraphs available as competitors.
    """
    vals=X.T[None].astype(np.float32)
    graphs=[tuple(range(6))]
    cost=np.zeros(1)
    result=dict.fromkeys(range(6))
    while vals.shape[1]>1:
        B,d,n=vals.shape
        ii,jj,kk=actions(d)
        y=np.broadcast_to(Y,(B,n)).astype(np.float32)
        if rule=='learned':
            F,z=features(vals,y)
            L=logits(F,net)
        else:
            z=apply(vals[:,ii],vals[:,jj],kk[None,:,None])
            # Conventional univariate fit preferred. Displaced variables
            # break ties through the size of their residual correlation.
            u=z-z.mean(-1,keepdims=True)
            v=y[:,None,:]-y.mean(-1,keepdims=True)[:,None,:]
            L=(u*v).sum(-1)/np.sqrt((u*u).sum(-1)*(v*v).sum(-1)+.0001)*5
        log=L-L.max(1,keepdims=True)
        log-=np.log(np.exp(log).sum(1,keepdims=True))
        scores=(log+cost[:,None]).ravel()
        bill['rewrites']+=len(scores)
        bill['rewrite_rows']+=len(scores)*n
        order=np.argsort(-scores,kind='stable')
        distinct=set()
        gs,vs,bs=[],[],[]
        for p in order:
            r,j=divmod(int(p),len(ii))
            a,b,k=ii[j],jj[j],kk[j]
            g=graphs[r]
            h=canonical(k,g[a],g[b])
            left=[i for i in range(d) if i not in (a,b)]
            nxt=tuple(g[i] for i in left)+(h,)
            key=frozenset(nxt)
            if key in distinct:continue
            distinct.add(key)
            result.setdefault(h,None)
            gs.append(nxt)
            vs.append(np.vstack([vals[r,left],z[r,j]]))
            bs.append(scores[p])
            if len(gs)==width:break
        bill['saved']+=len(gs)
        graphs,vals,cost=gs,np.stack(vs),np.array(bs)
    return list(result)

def predict(programs,X):
    memo={}
    def walk(t):
        if isinstance(t,int):return X[:,t]
        if t not in memo:
            k,l,r=t
            a,b=walk(l),walk(r)
            memo[t]=(lambda:a+b,lambda:np.maximum(a,b),lambda:np.minimum(a,b),lambda:abs(a-b))[k]()
        return memo[t]
    return np.stack([walk(t) for t in programs])

def size(t):
    return 0 if isinstance(t,int) else 1+size(t[1])+size(t[2])

def fit(A,y):
    # Fresh calibration is allowed an offset and polarity.
    e=A-y
    f=-A-y
    sign=np.where(e.var(1)<=f.var(1),1,-1)
    shift=(y-A*sign[:,None]).mean(1)
    error=np.minimum(e.var(1),f.var(1))
    return sign,shift,error

def select(programs,X,y,cap=24):
    A=predict(programs,X)
    sign,shift,err=fit(A,y)
    top=np.lexsort((np.arange(len(programs)),list(map(size,programs)),err))[:cap]
    return [programs[i] for i in top],sign[top],shift[top],err[top]
