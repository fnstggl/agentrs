"""Induce guard sets from count changes, then infer which guards share a delayed state."""
from itertools import combinations,permutations
from functools import lru_cache
import numpy as np

N=16
ALL=(1<<N)-1

@lru_cache(None)
def domain():
    return np.array([sum(1<<j for j in a) for k in range(1,5) for a in combinations(range(N),k)],int)

def ranks(xs):
    p=np.zeros((len(xs),N),np.int16)
    for i,x in enumerate(xs):
        v=0
        for j,z in enumerate(x):
            p[i,(z^v).bit_length()-1]=j
            v=z
    return p

def boundaries(X,Y,direction):
    # Each monotone path gives a multiset of times of change.
    X,Y=np.asarray(X),np.asarray(Y)
    if direction:
        X,Y=ALL^X[:,N:2*N],Y[:,N-1,None]-Y[:,N:2*N]
    else:
        X,Y=X[:,:N],Y[:,:N]
    return ranks(X.tolist()),np.diff(Y,axis=1,prepend=0)

def support(p,d,U,work):
    # A guard can fire only at an observed event on every path.
    all_=U
    times=[]
    for v,delta in zip(p,d):
        work[0]+=len(all_)
        # form below uses the inverse rank map of the final valve
        t=np.zeros(len(all_),np.int16)
        for j in np.argsort(v):
            t[(all_&(1<<int(j)))!=0]=v[j]
        m=delta[t]>0
        all_=all_[m]
        times=[z[m] for z in times]+[t[m]]
    return all_,np.array(times).T

def decompose(U,t,d,work,cap=512):
    # Exact cover of observed increments. Branch first on the rarest
    # missing event. No replacement limits, repeated guards are legal.
    out=set()
    def rec(hi,rest,used):
        if len(out)>=cap:return
        if not rest[0].any():
            out.add(tuple(sorted(used)))
            return
        if not len(hi):return
        work[1]+=len(hi)
        v=t[hi]
        potential=(rest[np.arange(len(d)),v]>0).all(1)
        hi=hi[potential]
        if not len(hi):return
        v=v[potential]
        idx=min(((np.count_nonzero(v[:,j]==i),j,i) for j,i in zip(*np.nonzero(rest))))
        for k in hi[v[:,idx[1]]==idx[2]]:
            r=rest.copy()
            r[np.arange(len(d)),t[k]]-=1
            rec(hi,r,used+[int(U[k])])
    rec(np.arange(len(U)),d,[])
    return sorted(out)

def simulate(G,x):
    active=[False]*len(G)
    for w in x:
        for i,(a,b) in enumerate(G):
            if w&a==a:active[i]=True
            elif w&b==0:active[i]=False
        yield sum(active)

def responses(gs,words):
    # rows of gs, columns of words, time
    if not gs:return np.zeros((0,len(words),len(words[0])),np.int16)
    ab=np.array(gs,dtype=int).reshape(len(gs),-1,2)
    a,b=ab[:,:,0,None],ab[:,:,1,None]
    X=np.array(words).T
    state=np.zeros((len(gs),a.shape[1],len(words)),bool)
    v=[]
    for w in X:
        state=((w&a)==a)|(state&((w&b)!=0))
        v.append(state.sum(1,dtype=np.int16))
    return np.stack(v,2)

def candidates(l,r,work,cap=30000):
    G=set()
    for a in l:
        for b in r:
            for perm in permutations(b):
                work[2]+=1
                if all(v&w for v,w in zip(a,perm)):G.add(tuple(sorted(zip(a,perm))))
                if len(G)>=cap:return sorted(G)
    return sorted(G)

def learner(before,X,Y,work):
    sign=Y[0][N-1]<Y[0][2*N-1]
    top=max(Y[0])
    Z=np.array(Y)
    Z=(top-Z if sign else Z)-responses([before],X)[0]
    K=[]
    for i in (0,1):
        p,d=boundaries(X,Z,i)
        u,t=support(p,d,domain(),work)
        K.append(decompose(u,t,d,work))
    return candidates(*K,work),Z,sign

def spectrum(seed,kind):
    from .pressure_host import assembly,device,setup
    donor,G=assembly(seed,kind)
    F=device(G,kind=='reverse')
    X=setup(seed)
    Y=list(map(F,X))
    work=[0,0,0]
    gs,*_=learner(donor,X,Y,work)
    return len(gs),tuple(sorted(G[len(donor):])) in gs,work
