"""Fixed coverage Bayes lower risk and an implementable 32-word challenger."""
import ctypes as ct
from itertools import combinations
from math import log,sqrt
import os
import json
import time
import sys
import numpy as np
from resolver.design import fixed

N=120
NT=2*N+1
H=2**15
SIZE=16384
SEED=10712094
SETS=[sum(1<<j for j in p) for p in combinations(range(10),3)]
IDS=np.array([1023]+SETS+[q+1024 for q in SETS],np.int32)


def lib():
    f=ct.CDLL(os.environ['RESOLVER_FLOOR_LIB'])
    f.prefix16.argtypes=[ct.c_void_p]*2
    f.prefix16.restype=ct.c_uint64
    f.cold32.argtypes=[ct.c_int]+[ct.c_void_p]*8
    f.cold32.restype=ct.c_int
    return f


def gram():
    # tab[a,b,c,k] averages E[flag_1 flag_2] across goal lengths.
    tab=np.zeros((11,11,11,2))
    for a in range(1,11):
        for b in range(1,11):
            for c in range(max(0,a+b-10),min(a,b)+1):
                u=a+b-c
                for length in range(12,19):
                    total=10**length
                    both=total-(10-a)**length-(10-b)**length+(10-u)**length
                    same=c*((total-(10-u)**length)//u)
                    mixed=c*sum((10-u)**i*9**(length-i-1) for i in range(length))
                    tab[a,b,c,0]+=(both+same)/(28*total)
                    tab[a,b,c,1]+=(both+mixed)/(28*total)
    n=np.arange(1024)
    size=np.array([int(j).bit_count() for j in n])
    pair=tab[size[:,None],size[None,:],size[n[:,None]&n]]
    x,y=pair[:,:,0],pair[:,:,1]
    return np.ascontiguousarray(np.block([[x,y],[y,x]]))


def flag(rule,w):
    for t in w:
        j=t//2
        if (int(rule)>>j)&1:
            if rule<1024:return t&1
            return next(q&1 for q in reversed(w) if q//2==j)
    return 0


def codes(x):
    assert len(x) in (16,32) and x[0]==[]
    return np.array([sum(flag(a,w)<<j for j,w in enumerate(x[1:])) for a in IDS],np.uint32)


def prefix(f,z,K):
    # Integer joint masses with common denominator 120^3 * 3^16.
    assert z.max()<H
    den=N**3*3**16
    joint=np.zeros((H,NT+N),np.uint64)
    joint[z[0],0]=den
    joint[z[1:1+N],np.arange(1,1+N)]=den//N
    leaves=[]
    for s in (1,1+N):
        a=np.zeros((H,N),np.uint64)
        visited=f.prefix16(z[s:s+N].ctypes.data,a.ctypes.data)
        assert visited>0 and int(a.sum())==den
        assert np.all(a.sum(axis=0)==den//N)
        joint[:,s+N:s+2*N]=a
        leaves.append(visited)
    basis=np.concatenate((IDS[:N+1], IDS[1:]))
    M=K[np.ix_(basis,basis)]
    small=M[1:1+N,1:1+N]
    assert np.array_equal(small,M[1+2*N:,1+2*N:])
    e2=small.trace()/(3*N)+2*small.mean()/3
    second=np.array([M[0,0],small.trace()/N,e2,e2])
    def mix(p):
        w=np.array(p)/sum(p)
        weight=np.repeat(w,[1,N,N,N])
        a=weight*joint/den
        mass=a.sum(axis=1)
        assert abs(mass.sum()-1)<1e-12
        obs=mass>0
        norm=a[obs]/np.sqrt(mass[obs,None])
        l2=float(((norm@M)*norm).sum())
        return dict(atoms=int(obs.sum()),second=float(second@w),mean_squared_norm=l2,
                    risk=float(second@w)-l2)
    arms=dict(Plain=[1,0,0,0],Solo=[0,1,0,0],Choose=[0,0,1,0],Revise=[0,0,0,1],
              dynamic=[0,0,1,1],balanced=[2,1,1,1])
    return dict(leaves=leaves,den=den,risks={k:mix(v) for k,v in arms.items()})


def evaluate(f,z,Y,K):
    n=len(Y)
    out=np.empty((n,6),np.int32)
    cost=np.empty((n,4))
    counters=np.empty((n,5),np.uint64)
    sec=np.empty(n)
    assert Y.dtype==np.uint32 and Y.flags.c_contiguous and z.shape==(NT,)
    assert K.shape==(2048,2048) and K.flags.c_contiguous and K.dtype==np.float64
    ret=f.cold32(n,*(q.ctypes.data for q in (z,Y,IDS,K,out,cost,counters,sec)))
    if ret!=0:raise AssertionError('unsupported transcript')
    assert out.min()>=0 and out.max()<2048
    assert (cost[counters[:,:4]>0]>=-1.e-10).all()
    assert (cost[counters[:,:4]>0]<=0.50000000001).all()
    return out,cost,counters,sec


def world(z):
    r=np.random.Generator(np.random.PCG64(SEED))
    hidden=r.integers(N,size=(SIZE,3))
    coding=r.integers(2,size=SIZE)
    switch=r.integers(3,size=(SIZE,32))
    s=np.take_along_axis(hidden,switch[:,1:],axis=1)
    bits=np.arange(31,dtype=np.uint32)
    def observations(off):
        word=(z[s+off]>>bits)&1
        # Materialize and undo display, including the empty reading.
        signed=np.column_stack([np.zeros(SIZE,np.uint32),word])^coding[:,None]
        return ((signed[:,1:]^signed[:,0,None])<<bits).sum(axis=1,dtype=np.uint32)
    return np.column_stack([observations(1),observations(N+1)])


def simulate(f,z,K,early):
    static=z[:1+N].copy()
    votes,loss,work,sec=evaluate(f,z,static,K)
    assert np.max(sec)<15
    ctrl=(2*loss[0,0]+loss[1:,1].mean())/5
    controls=dict(Plain_and_Flip=float(loss[0,0]),Solo=float(loss[1:,1].mean()))
    samples=world(z)
    out,cost,numbers,durations=evaluate(f,z,samples.ravel(),K)
    assert cost[::2,2].min()>-1 and cost[1::2,3].min()>-1
    assert np.max(durations)<15
    c,r=cost[::2,2],cost[1::2,3]
    batch=dict(Choose=c,Revise=r,dynamic=(c+r)/2,balanced=ctrl+(c+r)/5)
    # Population risk of any convex combination of votes vs a true mixture
    # is bounded by the largest squared distance between one pair.
    dist=K.diagonal()[IDS,None]+K.diagonal()[None,:]-2*K[IDS]
    diameter=float(dist.max())
    assert diameter<=.5+1.e-12
    def interval(key,x):
        d=0.2 if key=='balanced' else 0.5
        sd=float(np.std(x,ddof=1))
        t=log(2*8/.05)
        n=len(x)
        rad=sqrt(2*t/n)*sd+7*d*t/(3*(n-1))
        mean=float(x.mean())
        gap=early['risks'][key]['risk']-mean
        return dict(mean=mean,sd=sd,radius=rad,gap=gap,interval=[gap-rad,gap+rad])
    return dict(samples=SIZE,seed=SEED,controls=controls,
                max_distance=diameter,results={k:interval(k,v) for k,v in batch.items()},
                unique_observations=[len(np.unique(v)) for v in samples.T],
                unique_plans=len(np.unique(np.sort(out,axis=1),axis=0)),
                calls=len(out)+len(votes),triples_per_call=590480,
                positive_counts_and_scores=(work.sum(0)+numbers.sum(0)).tolist(),
                max_seconds=float(max(durations.max(),sec.max())),
                total_seconds=float(durations.sum()+sec.sum()))


def run():
    f=lib()
    x=fixed('coverage')
    K=gram()
    t=time.process_time()
    early=prefix(f,codes(x[:16]),K)
    print('16 completed',time.process_time()-t,early,file=sys.stderr,flush=True)
    report=simulate(f,codes(x),K,early)
    print(json.dumps(dict(schedule=x,prefix=early,cold=report),indent=2))


if __name__=='__main__':
    run()
