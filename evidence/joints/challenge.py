"""Independent forecast-directed buyer and exhaustive calibrated graph projection."""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
from itertools import product
import os
import numpy as np

N=1058
D=1<<20
G=24*4096
OPEN=[[],[0,1]]
MENU=3072
RANK=96
ACTIVE=128
SHORTLIST=128
PARTS=[(s,p) for s,p in [(False,(15,)*5),(True,(15,)*5)]]
PARTS.extend((False,x) for p in ((9,6),(14,13,11,7)) for x in product(p,repeat=5))
ID=np.array([s*D+sum(k<<(4*i) for i,k in enumerate(p)) for s,p in PARTS],np.int32)
PRIOR=np.array([.4,.2]+[.2/32]*32+[.2/1024]*1024)
RATES=np.array([([1-f/20,m/20] if b else [f/20,1-m/20])
                for b,f,m in product(range(2),(1,3,5),(1,3,5))])


def _native():
    i,p=ct.c_int,ct.c_void_p
    lib=ct.CDLL(os.environ['JOINTS_CHALLENGE_LIB'])
    for name,args,ret in [('truth',[i,p,p,p],None),('kernel',[i,p,p],None),
                         ('expand',[i,p,i,p,p,p,p],i),
                         ('score',[i,p,ct.c_uint32,i]+[p]*8,i),
                         ('goal_mean',[i,p,p,ct.c_double,p],None)]:
        fn=getattr(lib,'joint_'+name)
        fn.argtypes=args
        fn.restype=ret
    return lib


def _pack(x):
    a=np.zeros((len(x),11),np.uint8)
    for i,w in enumerate(x):
        if type(w)!=list or len(w)>6 or any(type(t)!=int or t<0 or t>87 or
                (t>=8 and ((t-8)//4)%4==(t%4)) for t in w):
            raise ValueError('word')
        a[i,0]=len(w)
        a[i,1:1+len(w)]=w
    return a


def _clean(lib,w):
    assert w.ndim==2 and w.shape[1]==11 and w.dtype==np.uint8 and w.flags.c_contiguous
    z=np.empty((len(w),N),np.uint8)
    lib.joint_truth(len(z),w.ctypes.data,ID.ctypes.data,z.ctypes.data)
    return z


def _integration():
    # Each contiguous 24-row block covers all length and clamp-count strata.
    # The input order is immaterial to joint satisfaction.
    r=np.random.Generator(np.random.PCG64(16204375))
    w=np.zeros((G,11),np.uint8)
    for j in range(24):
        a=w[j::24]
        length,count=3+j//3,j%3
        a[:,0]=length
        if count:
            i=r.integers(4,size=len(a))
            a[:,1]=2*i+r.integers(2,size=len(a))
            if count==2:
                b=r.integers(3,size=len(a))
                a[:,2]=2*(b+(b>=i))+r.integers(2,size=len(a))
        k,i,b=(r.integers(n,size=(len(a),length-count)) for n in (5,4,3))
        a[:,count+1:length+1]=8+16*k+4*i+b+(b>=i)
    return w


def _common(lib):
    w=_integration()
    clean=_clean(lib,w)
    counts=clean.sum(0)
    bitsets=np.ascontiguousarray(np.packbits(clean,axis=0,bitorder="little").T).view(np.uint64)
    K=np.empty((N,N))
    lib.joint_kernel(G//64,bitsets.ctypes.data,K.ctypes.data)
    if not np.array_equal(K.diagonal(),counts):raise ArithmeticError('joint kernel')
    K/=G
    K-=np.outer(counts/G,counts/G)
    eig,vec=np.linalg.eigh(K)
    values=eig[-RANK:].copy()
    vectors=np.ascontiguousarray(vec[:,-RANK:])
    tail=float(eig[-RANK-1])
    residual=K-(vectors*values)@vectors.T
    clean=np.packbits(clean,axis=1,bitorder="little")
    terms=np.empty(24000000,np.uint32)
    offsets=np.empty(4*G,np.int32)
    freq=np.empty(2*D)
    stats=np.zeros(4,np.int64)
    count=lib.joint_expand(G,w.ctypes.data,len(terms),terms.ctypes.data,
                           offsets.ctypes.data,freq.ctypes.data,stats.ctypes.data)
    if count<=0:raise ArithmeticError(('expansion',count))
    if not np.array_equal(freq[ID],counts):raise ArithmeticError('truth mismatch')
    return dict(clean=clean,K=K,residual=residual,values=values,vectors=vectors,tail=tail,terms=terms[:count],offsets=offsets,freq=freq),dict(
        goals=G,goal_sha256=sha256(w).hexdigest(),truth_tests=N*G,gram_pairs=N*(N+1)//2,rank=RANK,tail=tail,
        assignments=16*int(stats[2]),expanded=int(stats[3]),minimal=int(stats[0]),entries=count,largest=int(stats[1]),
        frequency_sums=20*D)


def _bank(lib):
    # Exact predicates for pooled tests on specified terminal positions.
    words=OPEN+[[2,3],[3,4]]
    for u,v in product(range(2),repeat=2):
        for slots in range(1,1024):
            if slots.bit_count()>4:
                continue
            words.append([u,2+v]+[8+16*(j//2)+(1 if j%2==0 else 4)
                                  for j in range(10) if (slots>>j)&1])
    # Vary the wiring while keeping most measurements informative.
    r=np.random.Generator(np.random.PCG64(52010419))
    for t in range(16000):
        k=t%3
        a=[0,2+(t//3)%2][:k] if (t//6)%2==0 else [1,2+(t//3)%2][:k]
        length=int(r.integers(max(3,k+2),7))
        if (t//12)%2==0:
            # clamped or closed chain
            path=[0,2,1] if k==2 else [0,2,1,0]
            if length-k>=4:
                path.insert(1,3)
            for i,j in zip(path,path[1:]):
                if len(a)==length:break
                if r.integers(2):i,j=j,i
                a.append(int(8+16*r.integers(5)+4*i+j))
        while len(a)<length:
            i,b=r.integers(4),r.integers(3)
            a.append(int(8+16*r.integers(5)+4*i+b+(b>=i)))
        words.append(a)
    values=_clean(lib,_pack(words))
    keep=[]
    seen=set()
    for i,v in enumerate(np.packbits(values,axis=1)):
        key=v.tobytes()
        if key not in seen:
            seen.add(key)
            keep.append(i)
    if len(keep)<MENU or keep[:2]!=[0,1]:
        raise ArithmeticError('menu')
    idx=keep[:MENU]
    pack=_pack([words[i] for i in idx])
    return [words[i] for i in idx],values[idx].astype(float),dict(bank_draws=len(words),
          bank_unique=len(keep),bank_size=len(idx),bank_sha256=sha256(pack).hexdigest(),
          bank_truth_tests=len(words)*N)


@lru_cache(maxsize=1)
def _state():
    lib=_native()
    state,work=_common(lib)
    menu,z,counts=_bank(lib)
    return dict(**state,menu=menu,z=z,lib=lib,work=dict(**work,**counts))


def setup():
    """Meter common synthetic design integration and probe generation once."""
    return _state()['work'].copy()


def menu():
    """Canonical order used for proposal IDs and commitments."""
    return [w.copy() for w in _state()['menu']]


def _posterior(x,y):
    n=len(x)
    if (type(x)!=list or type(y)!=list or n!=len(y) or not 0<=n<=32 or
            any(type(b)!=int or b not in (0,1) for b in y)):
        raise ValueError('purchases')
    lib=_state()['lib']
    paid=_pack(x)
    z=_clean(lib,paid)
    k,h=np.indices((n+1,n+1))
    total=sum(y)
    # Binomial likelihood of this ordered bit transcript. Impossible
    # count combinations are never looked up.
    u,v=RATES.T
    mass=(u**np.maximum(total-h,0)[...,None]*(1-u)**np.maximum(n-total-k+h,0)[...,None]*
          v**h[...,None]*(1-v)**np.maximum(k-h,0)[...,None])
    head=(mass@RATES)/mass.sum(2,keepdims=True)
    counts=z.sum(0)
    hits=np.asarray(y,dtype=int)@z
    q=PRIOR[:,None]*mass[counts,hits]
    q/=q.sum()
    if not np.isfinite(q).all():raise ArithmeticError('posterior')
    detail=[float(q[0,:9].sum()),float(q[0,9:].sum())]+[
         float(a.sum()) for a in (q[1],q[2:34],q[34:])]
    return paid,q,np.ascontiguousarray(head),dict(posterior=detail,prior_models=N,
        assignments=N*18,observations=n,observation_tests=n*N,head_slots=(n+1)**2)


def _commit(*arrays):
    d=sha256()
    for a in arrays:
        b=np.asarray(a)
        if b.dtype.kind=='f':b=np.rint(1.e13*b)
        d.update(np.ascontiguousarray(b,dtype='<i8').tobytes())
    return d.hexdigest()


def _gain(A,q):
    u,v=RATES.T
    delta=v-u
    a=float((q@u).sum())
    d=q@delta
    p=a+A@d
    c=q@(u*delta)
    e=q@(delta*delta)
    a2=float((q@(u*u)).sum())
    def utility(state):
        # Covariance with a future probability is linear in its latent
        # satisfaction vector. Split the constant and centered terms.
        coeff=A*e
        coeff+=c
        coeff-=p[:,None]*d
        offset=a2+A@c-a*p+coeff@(state['freq'][ID]/G)
        base=offset**2
        denom=p*(1-p)
        P=coeff@state['vectors']
        norm=np.einsum('ij,ij->i',coeff,coeff)
        remaining=np.maximum(0,norm-np.einsum('ij,ij->i',P,P))
        lower=(base+(P*P)@state['values'])/denom
        upper=lower+state['tail']*remaining/denom
        # Restore the residual block on high-probability hypotheses. The
        # omitted contribution to residual norm is bounded by the spectral
        # radius and the coefficient norm on the complement of the block.
        active=np.argsort(-np.rint(e*1.e13),kind='stable')[:ACTIVE]
        high=np.ascontiguousarray(coeff[:,active])
        block=state['residual'][np.ix_(active,active)]
        rest=np.maximum(0,norm-np.einsum('ij,ij->i',high,high))
        deficit=np.sqrt(rest*state['tail']/denom)
        have=np.sqrt(np.maximum(0,np.einsum('ij,ij->i',high@block,high))/denom)
        coarse=lower+have**2
        upper=np.minimum(upper,lower+(have+deficit)**2)
        lower=lower+np.maximum(0,have-deficit)**2
        return coeff,base,denom,coarse,upper,lower,active
    if np.any((p<=0)|(p>=1)):raise ArithmeticError('predictive')
    return p,utility


def acquisition(x,y):
    """Reconstruct every candidate forecast, both passes and their scores."""
    state=_state()
    n=len(x)
    if n>=32 or x[:2]!=OPEN[:n]:raise ValueError('prefix')
    _,q,_,bill=_posterior(x,y)
    if n<2:
        A=state['z'][n:n+1]
        p,_=_gain(A,q)
        return dict(p=p,coarse=np.empty(0),upper=np.empty(0),lower=np.empty(0),short=np.array([n]),
                    fine=np.empty(0),chosen=n,bill=bill)
    A=state['z']
    p,risk=_gain(A,q)
    def order(a):
        return np.argsort(-np.rint(a*1.e13),kind='stable')
    coeff,base,denom,coarse,upper,lower,active=risk(state)
    rank=order(np.clip(coarse,lower,upper))
    short=rank[upper[rank]>=lower.max()-1.e-12]
    unresolved=short[SHORTLIST:]
    short=short[:SHORTLIST]
    partial=coeff[short]
    fine=(base[short]+np.einsum('ij,ij->i',partial@state['K'],partial))/denom[short]
    winner=int(order(fine)[0])
    chosen=int(short[winner])
    bounds=upper.copy()
    bounds[short]=fine
    bill.update(active=ACTIVE,active_commit=_commit(active),contenders=len(short)+len(unresolved),unresolved=len(unresolved),
                gap=max(0.,float(bounds.max()-fine[winner])))
    return dict(p=p,coarse=coarse,lower=lower,upper=upper,short=short,fine=fine,chosen=chosen,bill=bill)


class Buyer:
    """No per-case state. Rebuild the full posterior on every purchase."""
    def choose(self,x,y):
        a=acquisition(x,y)
        i=a['chosen']
        w=_state()['menu'][i].copy()
        j=0 if len(x)<2 else i
        c,h=a['coarse'],a['fine']
        trace=dict(**a['bill'],id=i,p=float(a['p'][j]),
            evaluated=len(a['p']),coarse=len(c),coarse_rank=RANK if len(c) else 0,
            refined=len(h),kernel_goals=G if len(h) else 0,
            products=len(c)*(N*RANK+ACTIVE**2)+len(h)*N*N,repeat=x.count(w),short=a['short'].tolist(),
            gain=None if not len(h) else float(h[a['short']==i][0]),
            commitment=_commit(a['p'],c,a['lower'],a['upper'],a['short'],h))
        return w,trace


def _score(x,y):
    n=len(x)
    if not 2<=n<=32:raise ValueError('budget')
    state=_state()
    paid,q,head,bill=_posterior(x,y)
    u,v=RATES.T
    weights=q@(v-u)
    avg=float((q@u).sum())
    target=np.empty(G)
    state['lib'].joint_goal_mean(G,state['clean'].ctypes.data,weights.ctypes.data,avg,
                                   target.ctypes.data)
    second=float((q@(u*u)).sum()+(q@(v*v-u*u))@state['freq'][ID]/G)
    mask=sum(b<<j for j,b in enumerate(y))
    scores=np.empty(2*D)
    traces=np.empty(2*D,np.uint32)
    mean=np.zeros(1)
    args=[state[k] for k in ('terms','offsets','freq')]+[target,head,scores,traces,mean]
    best=state['lib'].joint_score(n,paid.ctypes.data,mask,G,*(a.ctypes.data for a in args))
    if best<0:raise ArithmeticError('projection')
    scores+=second
    if scores[best]<-1.e-9:raise ArithmeticError('loss')
    prior_best=int(ID[scores[ID].argmin()])
    def plan(k):
        bits=int(traces[k])
        p=head[bits.bit_count(),(bits&mask).bit_count()]
        return dict(id=k,loss=float(scores[k]),head=p.tolist(),clean=bits)
    rule=plan(best)
    bill.update(best=rule,prior=plan(prior_best),real_loss=second-float(target@target/G),
        goals=G,candidates=2*D,truth_pairs=G*N,paid_assignments=32*n,
        subset_sums=20*D,subset_unions=20*D,incidences=state['work']['expanded'],
        predicted_mean=float(mean[0]),variable_groups=2)
    return best,bill,scores,traces,target


def fit(x,y):
    """Return shift, five local masks and a JSON-safe work and decision record."""
    k,bill,_,_,_=_score(x,y)
    return bool(k>=D),[(k>>(4*j))&15 for j in range(5)],bill
