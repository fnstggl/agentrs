"""Blind structural proposals, pooled row search, and a disagreement buyer."""
from ctypes import CDLL,c_int,c_uint32,c_void_p
from functools import lru_cache
from itertools import combinations
import numpy as np
from . import port
from .records import CACHE,digest,require


@lru_cache(None)
def engine():
    lib=CDLL(str(CACHE/'sweep.so'))
    f=lib.sweep
    f.argtypes=[c_int]*3+[c_uint32]+[c_void_p]*3
    f.restype=c_int
    return f


def packed(x):
    a=np.asarray(x)
    require(a.ndim==1 and a.dtype.kind=='i' and 1<=len(a)<=4096 and
            a.min()>=0 and a.max()<4096,'mask array')
    z=np.zeros((12,32*((len(a)+31)//32)),np.uint8)
    z[:,:len(a)]=(a[None]>>np.arange(12)[:,None])&1
    return np.packbits(z,axis=1,bitorder='little').view('<u4')


def unpack(a,n):
    # [model,site,word] -> [model,case,site]
    return np.unpackbits(np.ascontiguousarray(a).view('u1'),axis=2,
                         bitorder='little',count=n).transpose(0,2,1)


def maj(a,b,c):
    return (a&b)|((a|b)&c)


def simulate(mode,rows,x,n):
    r=np.arange(len(rows))[:,None]
    a,b,c=rows.transpose(2,0,1)
    current=np.broadcast_to(x,(len(r),*x.shape))
    first=current
    for j in range(1 if mode==1 else n):
        last=first if mode==3 else current
        first,current=current,maj(last[r,a],current[r,b],current[r,c])
    return current


def predict(bank,x,n):
    return np.concatenate([simulate(m,h,x,n) for m,h in enumerate(bank,1)])


def start(x,y):
    port.check(x,y)
    require(y[0] in (0,4095),'opening')
    u,v=packed(x),packed([a^y[0] for a in y])
    cost=int(np.bitwise_count(u^v).sum())
    return u,v,dict(offset=y[0],base=cost)


def generate(r,count,mode):
    if mode!=3:
        choices=np.array(list(combinations(range(11),3)),np.int32)
    else:
        choices=np.array([(i,j,k) for i in range(11) for j,k in combinations(range(11),2)
                          if i!=j and i!=k],np.int32)
    a=choices[r.integers(len(choices),size=(count,12))]
    return a+(a>=np.arange(12)[None,:,None])


def select(bank,j):
    for m,a in enumerate(bank,1):
        if j<len(a):
            return [m,a[j].tolist()]
        j-=len(a)
    raise ValueError('out of support')


def simple(x,y,m):
    u,v,w=start(x,y)
    if m=='old' or not w['base']:
        return [0,[]],w
    require(m in ('library','random'),'arm')
    r=np.random.default_rng(435105 if m=='library' else [435106,len(x)])
    count=4096 if m=='library' else 32768
    bank=[generate(r,count,k) for k in (1,2,3)]
    gap=np.bitwise_count(predict(bank,u,2)^v).sum((1,2))
    j=int(gap.argmin())
    s=[0,[]] if w['base']<=gap[j] else select(bank,j)
    return s,dict(w,proposals=3*count,index=j,best=int(gap[j]),
                  rows=digest(np.concatenate(bank).tobytes()),loss=digest(gap.tobytes()))


def chains(u,v,m,reps,passes):
    require(u.shape==v.shape==(12,1) and u.dtype==v.dtype==np.uint32 and
            u.flags.c_contiguous and v.flags.c_contiguous and
            1<=reps<=512 and 1<=passes<=96 and m in (1,2,3),'packed prefix')
    out=np.empty((reps,38),np.int32)
    seed=435107+m
    actual=engine()(m,reps,passes,seed,u.ctypes.data,v.ctypes.data,out.ctypes.data)
    require(actual==reps*passes*12*(495 if m==3 else 165),'row proposals')
    rows=out[:,2:].copy().reshape(-1,12,3)
    require(rows.min()>=0 and rows.max()<12,'indices')
    pred=simulate(m,rows,u,2)
    errors=np.bitwise_count(pred^v).sum((1,2))
    require(np.array_equal(errors,out[:,0]),'incremental cost')
    return rows,out[:,0],dict(seed=seed,passes=passes,starts=reps,evaluations=actual,
        losses=out[:,0].tolist(),steps=out[:,1].tolist(),path=digest(out.tobytes()))


def pool(u,v,reps,passes):
    runs=[chains(u,v,m,reps,1 if m==1 else passes)for m in (1,2,3)]
    bank=[r[0]for r in runs]
    err=np.concatenate([r[1]for r in runs])
    # Simpler exact models are plausible explanations of every prediction.
    # Use a soft distribution if no explanation is exact.
    w=np.exp(-2.0*(err-err.min()))
    if not err.min():
        w=(err==0).astype(float)
    return bank,err,w/w.sum(),[r[2] for r in runs]


def solve(x,y,reps=48,passes=28):
    u,v,z=start(x,y)
    if not z['base']:
        return [0,[]],dict(z,minimum=[0,[]])
    a,err,p,work=pool(u,v,reps,passes)
    j=int(err.argmin())
    minimum=select(a,j) if err[j]<z['base'] else [0,[]]
    probes=np.random.default_rng(435110).integers(4096,size=384)
    t=packed(probes)
    m=np.concatenate([unpack(predict(a,t,n),len(probes)) for n in (3,5)],axis=1)
    rows=m.reshape(len(err),-1).astype(float)
    quality=rows@(p@rows*2-1)
    # Select a paid minimizer by estimated agreement, with deterministic ties.
    pick=int(np.where(err==err.min(),quality.round(8),-np.inf).argmax())
    return select(a,pick),dict(z,work=work,minimum=minimum,index=pick,
            synthetic=digest(m.tobytes()),agreements=digest(quality.round(8).tobytes()))


def buyer(ask):
    x,y,events=[],[],[]
    r=np.random.default_rng(435111)
    pool6=np.array([i for i in range(2048) if i.bit_count()==6])
    for j in range(32):
        if j<2:
            w=port.OPEN[j]
            events.append([w,w^(y[0] if y else 0)])
        else:
            u,v,z=start(x,y)
            options=r.choice(pool6,160,replace=False)
            options=options[~np.isin(options,x)]
            a,err,p,logs=pool(u,v,10,15)
            votes=unpack(predict(a,packed(options),2),len(options))
            q=(p@votes.reshape(len(err),-1)).reshape(-1,12)
            gap=(q*(1-q)).sum(1)
            m=int(gap.round(12).argmax())
            w=int(options[m])
            est=sum(int(t>=.5)<<i for i,t in enumerate(q[m]))^y[0]
            events.append(dict(w=w,estimate=est,prob=q[m].tolist(),score=float(gap[m]),
                 logits=digest(gap.round(12).tobytes()),options=digest(options.tobytes()),
                 candidates=[z['path']for z in logs],work=sum(z['evaluations'] for z in logs)))
        y.append(ask(w))
        x.append(w)
    return dict(x=x,y=y,events=events)
