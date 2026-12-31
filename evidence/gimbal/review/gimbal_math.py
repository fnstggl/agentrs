"""Finite catalog proofs and a schedule-specific information challenge."""
from math import comb
from itertools import product,combinations
from collections import Counter
import json,time
import numpy as np
if __package__:
    from . import hub
    from .gimbal_trials import matrix,fixture
else:
    import hub
    from gimbal_trials import matrix,fixture

A=hub.A
M=hub.M
NEG=hub.NEG
SIGNS=(-1,0,1)


def central_counts(n):
    """Count ordered assignments by exact number of slots commuting with all."""
    masks=[sum(1<<i for i,b in enumerate(row) if not b)for row in NEG]
    states={(1<<24)-1:1}
    binom=[]
    for r in range(n+1):
        binom.append(comb(n,r)*sum(m*z.bit_count()**(n-r) for z,m in states.items()))
        after=Counter()
        for z,m in states.items():
            for i,mask in enumerate(masks):
                if z>>i&1:
                    after[z&mask]+=m
        states=after
    out=[0]*(n+1)
    for j in range(n,-1,-1):
        out[j]=binom[j]-sum(comb(k,j)*out[k] for k in range(j+1,n+1))
    assert min(out)>=0 and sum(out)==24**n and out[n-1]==0
    return out


def counts(n):
    k=central_counts(n)
    frame=k[-1]+sum(v*2**(n-h) for h,v in enumerate(k[:-1]))
    clutch=k[-1]+sum(v*2**(2*n-h) for h,v in enumerate(k[:-1]))
    basis=24**n*2**n
    equal=(k[-1]*2**n+sum(k[:-1]))/basis
    delayed=sum(v*(2**h-1) for h,v in enumerate(k[:-1]))/basis
    return dict(ordered=24**n,central_histogram=k,abelian=k[-1],frame=frame,clutch=clutch,
                union=clutch+24**n-1,common_p_f_agree=equal,
                common_p_f_pair_only=delayed)


def separation():
    pairs=np.argwhere(NEG)
    for j,i in pairs:
        a,b=M[j,i],M[i,j]
        assert a!=b and NEG[a,i] and NEG[b,i]
        # One probe can discriminate switching from staying for either first side.
        mid=M[i,a]
        assert np.any((A[mid]!=A[M[a,i]]) & (A[mid]!=A[M[i,b]]))
        for h in np.flatnonzero(~NEG[i]):
            assert NEG[M[j,h],i] and NEG[M[h,j],i]
    sensor={}
    for size in range(1,9):
        sensor[size]=max(len(np.unique(A[:,ids],axis=0))for ids in combinations(range(9),size))
    assert sensor[5]<24 and sensor[6]==24 and len(np.unique(A[:,hub.OPEN[0]],axis=0))==24
    codes=A[:,hub.OPEN[0]]
    separation=np.square(codes[None]-codes[:,None]).sum(2)
    assert int(separation[np.triu_indices(24,1)].min())==3
    j,i=map(int,pairs[0])
    p=[j,i]+[0]*10
    left=[2,p,[0]*12,[]]
    right=[3,p,[1]*12,[1]*12]
    probes=[[9*a+r,9*b+s]for a,b in product(range(13),repeat=2)for r,s in product(range(9),repeat=2)]
    assert np.array_equal(matrix(left,probes),matrix(right,probes))
    w=[9,18,18+int(np.flatnonzero(A[M[M[j,i],i]]!=A[M[i,M[j,i]]])[0])]+[0]*5
    one=matrix(left,[w])[0]
    other=matrix(right,[w])[0]
    assert (one[:2]==other[:2]).all() and one[2]!=other[2]
    return dict(noncommuting_ordered_pairs=len(pairs),max_distinct_singleton=sensor,
                minimum_separation_squared=3,ordered_two_tick_tests=len(probes),
                rotations=p,word=w,frame=one.tolist(),clutch=other.tolist())


def prefix(h,mode):
    p,f,c,a,b,noise,goals=fixture(h)
    s=[mode,p,f,c if mode==3 else []]
    orders=[]
    class Stop(Exception):
        pass
    def observe(w):
        orders.append(w.copy())
        if len(orders)==16:
            raise Stop
        return (a*matrix(s,[w])[0]+b+noise[len(orders)-1]).tolist()
    try:
        hub.buyer(observe)
    except Stop:
        pass
    assert len(orders)==16 and orders[:13]==hub.OPEN
    untouched=sorted(set(range(1,13))-set((np.asarray(orders[13:])//9).ravel()))
    assert len(untouched)==9
    alt=[mode,p,f.copy(),c.copy() if mode==3 else []]
    for i in untouched:
        alt[2][i-1]^=1
        if mode==3:
            alt[3][i-1]^=1
    assert np.array_equal(matrix(s,orders),matrix(alt,orders))
    return s,alt,untouched,abs(a),goals


def lines():
    out=set()
    for i,j in combinations(SIGNS,2):
        for u,v in product(SIGNS,repeat=2):
            out.add(tuple(u+(v-u)*(t-i)/(j-i) for t in SIGNS))
    return np.array(sorted(out))


def paired(a,one,two):
    """Upper bound allowing an oracle partition of all fresh ticks into three labels."""
    count=np.bincount(3*(one+1)+two+1,minlength=9)
    z=lines()
    r=np.maximum(0.,1.-abs(z[:,:,None]-np.asarray(SIGNS))*a/2)
    pair=r[:,None,:,:,None]+r[None,:,:,None,:]
    best=pair.max(axis=2).reshape(len(z)**2,9)@count
    return float(max(best)/(2*len(one)))


def first_bound(s,hidden,a,goals):
    # All switching flags and all used frame flags revealed. Marginalize the others.
    mode,p,f,c=s
    deck=np.asarray([0]+p)
    choices=np.tile([0]+f,(2**len(hidden),1))
    choices[:,hidden]=np.array(list(product((0,1),repeat=len(hidden))))
    latchbit=np.array([0]+(c or [0]*12))
    quality=np.maximum(0.,1.-abs(np.subtract.outer(SIGNS,SIGNS))*a/2)
    total=0.
    for x in goals:
        u=np.zeros((len(choices),len(x)),int)
        latch=np.zeros(len(x),int)
        for cmd in x.T:
            k,sensor=divmod(cmd,9)
            v=deck[k]
            u=np.where(choices[:,k]^latch,M[v,u],M[u,v])
            latch^=latchbit[k]
            obs=A[u,sensor]
            cells=np.array([(obs==i).sum(0)for i in SIGNS])
            total+=(quality@cells).max(0).sum()
    return float(total/(sum(g.size for g in goals)*len(choices)))


def projected(mode,n=32):
    samples=[]
    for h in range(n):
        s,t,hidden,a,goals=prefix(h,mode)
        x=np.concatenate([matrix(s,w).ravel()for w in goals])
        y=np.concatenate([matrix(t,w).ravel()for w in goals])
        u=first_bound(s,hidden,a,goals)
        z=paired(a,x,y)
        p=s[1]
        d=int(NEG[np.ix_(p,p)].any(1)[np.asarray(hidden)-1].sum())
        remain=d+(9 if mode==3 and NEG[np.ix_(p,p)].any() else 0)
        samples.append((u,z,float((x!=y).mean()),2.**-remain))
    fields=('early_genie','frozen_pair','disagreement','exact_bound')
    return {key:dict(mean=float(np.mean(a)),min=min(a),max=max(a)) for key,a in zip(fields,zip(*samples))}


if __name__=='__main__':
    start=time.process_time()
    out=dict(counts=counts(12),separation=separation(),affine_lines=len(lines()),groups=32,
             frame=projected(2),clutch=projected(3))
    print(json.dumps(dict(out,cpu_seconds=time.process_time()-start),sort_keys=True,indent=1))
