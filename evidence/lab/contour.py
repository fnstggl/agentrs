"""Detect exact two-block quotients of empirical operations. Compose and lift new circuits."""
import numpy as np
from itertools import product
from .fold import learn,collect,classes,compile_graph,check,eval1,leaves,fit

def consolidate(t,T):
    used=sorted(set(leaves(t)))
    if len(used)!=2:return None
    X=np.zeros(64,dtype=int)
    out=np.zeros((11,11),dtype=int)
    for a,b in product(range(11),repeat=2):
        X[used]=a,b
        out[a,b]=eval1(t,X,T)
    return out if np.array_equal(out,out.T) else None

def teach(cal,episodes):
    # Inputs of these earlier problems have no recipe or relevant channel annotations.
    A=learn(cal)
    prior=[]
    log=[]
    from itertools import combinations
    for data,ask in episodes:
        cache={}
        def query(x):
            if tuple(x) not in cache:cache[tuple(x)]=ask(x)
            return cache[tuple(x)]
        # The second shot may revisit the same rows, but must never buy
        # a different transcript after inspecting failed answers.
        first=True
        for ids in reversed(list(combinations(range(len(A)),3))):
            slots=A[list(ids)]
            if first:
                t,B,X,Y,h,bill=collect(slots,(0,0,1),*data,query)
                first=False
            else:
                from .fold import initial,refine,prune,choose
                B=initial(X[:8],Y[:8],slots,bill)
                for i in range(8,16):
                    B=prune(refine(B,classes(X[:i]),classes(X[:i+1])),X[i:i+1],Y[i:i+1],slots,bill)
                t=choose(B,(0,0,1))
            ok=all(eval1(t,x,slots)==y for x,y in zip(X,Y))
            table=consolidate(t,slots) if ok else None
            log.append(dict(tree=t,ids=ids,ok=ok,counts=bill.copy(),events=h,Y=Y))
            if table is not None:break
        if table is not None and not any(np.array_equal(table,q) for q in A):
            prior.append(table)
            A=np.concatenate([A,table[None]])
    return np.array(prior,dtype=int),log

def factors(T):
    # Quotient is valid iff output block is a function of the two input blocks.
    # Enumerate all partitions, fixing symbol 0 to block 0 to remove duplicates.
    p=(np.arange(1,1024)[:,None] >> np.arange(10))&1
    p=np.column_stack((np.zeros(len(p),dtype=int),p))
    z=p.argmax(1)
    rows=np.arange(len(p))
    table=np.stack([np.stack([p[rows,g[a,b]] for a,b in ((0,0),(0,z),(z,0),(z,z))],1) for g in T],1)
    at=(p[:,:,None]*2+p[:,None,:]).reshape(len(p),-1)
    ok=np.ones(len(p),dtype=bool)
    for i,g in enumerate(T):
        ok &= (np.take_along_axis(table[:,i],at,1)==p[:,g.ravel()]).all(1)
    p=p[ok]
    if len(np.unique(p.T,axis=0))<11:return None
    return p,np.unique(table[ok],axis=0)

def catalog(T,depth=4):
    # A signature is a proof of equality on the full alphabet by separation.
    # Generate only one body per signature. Three formal signal variables.
    f=factors(T)
    if f is None:return [],0,[]
    cuts,ops=f
    inputs=np.array(list(product(range(2),repeat=3))).T
    groups=[[(j,np.tile(p,(len(ops),1))) for j,p in enumerate(inputs)]]
    seen={v.tobytes() for t,v in groups[0]}
    billed=0
    for n in range(1,depth+1):
        v=[]
        for i in range(n):
            for a,x in groups[i]:
                for b,y in groups[n-1-i]:
                    for k,g in enumerate(ops.transpose(1,0,2)):
                        z=np.take_along_axis(g,2*x+y,1)
                        billed+=1
                        if z.tobytes() not in seen:
                            v.append(((k,a,b),z))
                            seen.add(z.tobytes())
        groups.append(v)
    return [t for group in groups for t,_ in group],billed,cuts.tolist()

def bind(t,w):
    return int(w[t]) if type(t)==int else (t[0],bind(t[1],w),bind(t[2],w))

def values(t,X,T):
    if type(t)==int:return X[t]
    i,u,v=t
    return T[i,values(u,X,T),values(v,X,T)]

def bindings(groups):
    a=np.array([v[0] for v in groups])
    return np.array(np.meshgrid(a,a,a,indexing='ij')).reshape(3,-1).T

def filter_rows(t,A,X,Y,T,m):
    for x,y in zip(X,Y):
        if not len(A):break
        m[0]+=len(A)
        v=values(t,np.asarray(x)[A[:,:3]].T,T)
        A=A[np.where(A[:,3],10-v,v)==y]
    return A

def begin(X,Y,T,terms,m):
    w=bindings(classes(X))
    A=np.column_stack([np.tile(w,(2,1)),np.repeat([0,1],len(w))])
    return [filter_rows(t,A,X,Y,T,m) for t in terms]

def split(B,old,new):
    # Leaf occurrences with the same formal name must split together.
    # Never discard assignments on unused formal inputs during refinement.
    reps={j:q[0] for q in new for j in q}
    lookup=np.zeros((64,2),int)
    count=np.zeros(64,int)
    for q in old:
        parts=sorted(set(reps[i] for i in q))
        check(len(parts)<=2)
        lookup[q[0],:len(parts)]=parts
        count[q[0]]=len(parts)
    ret=[]
    for w in B:
        if not len(w):
            ret.append(w)
            continue
        x=w[:,:3]
        rows=[]
        for b in product(range(2),repeat=3):
            ok=(count[x]>b).all(1)
            if ok.any():rows.append(np.column_stack((lookup[x[ok],b],w[ok,3])))
        ret.append(np.concatenate(rows))
    return ret

def forecast(B,terms,T,offers,m):
    h=np.zeros((len(offers),11),int)
    cols=np.asarray(offers).T
    for w,t in zip(B,terms):
        if len(w):
            # Deterministic thinning affects the purchase only.
            z=w[::(len(w)+511)//512]
            v=values(t,cols[z[:,:3].T],T)
            v=np.where(z[:,3,None],10-v,v)
            np.add.at(h,(np.arange(len(offers)),v),1)
            m[1]+=v.size
    return h

def pick(B,terms,donor):
    for w,t in zip(B,terms):
        if len(w):
            return bind(t,w[0])
    return donor

def acquire(T,terms,donor,data,ask,blind=None):
    first,pools,tail=data
    X=first.copy()
    Y=list(map(ask,X))
    m=[0,0]
    B=begin(X,Y,T,terms,m)
    log=[]
    partition=classes(X)
    for level,n in enumerate((2,2,4)):
        offers=pools[level].copy()
        new=classes(X+offers)
        B=split(B,partition,new)
        partition=new
        for _ in range(n):
            h=forecast(B,terms,T,offers,m)
            idx=int(np.argmin((h*h).sum(1))) if blind is None else blind[len(log)]%len(offers)
            x=offers.pop(idx)
            log.append([idx,h[idx].tolist(),sum(map(len,B))])
            X.append(x)
            Y.append(ask(x))
            B=[filter_rows(t,w,[x],Y[-1:],T,m) for w,t in zip(B,terms)]
    t=pick(B,terms,donor)
    # Return the simplest surviving body. Output polarity is always refit.
    return t,X+tail,Y+list(map(ask,tail)),log,m,sum(map(len,B))
