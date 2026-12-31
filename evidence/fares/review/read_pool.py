"""Base trajectory, medoid and assignment proposal replay on public prefixes."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import argparse
import ctypes as ct
import json
import os
import numpy as np
if __package__:
    from .read_world import HERE,archive,clean,labels,require,sha
else:
    from read_world import HERE,archive,clean,labels,require,sha


@lru_cache(None)
def native():
    z=ct.CDLL(os.environ['FARES_READ_LIB'])
    z.replay.argtypes=[ct.c_int]*5+[ct.c_void_p]*5
    z.replay.restype=None
    z.forward.argtypes=[ct.c_int]*3+[ct.c_void_p]*3
    z.forward.restype=None
    return z


def unpack(row):
    m,b=map(int,row[:2])
    groups=sorted(np.flatnonzero(row[2:]==j).tolist() for j in range(4))if m>=2 else []
    s=[m,b,groups]
    labels(s)
    return s


def outputs(bank,x):
    a=np.ascontiguousarray(bank,'u1')
    b=np.ascontiguousarray(x,'u1')
    require(len(a)>0 and len(a)<=100000 and a.shape==(len(a),26)and a[:,2:].max()<=3)
    require(b.ndim==2 and len(b)>0 and 1<=b.shape[1]<=32 and b.max()<96 and len(a)*len(b)<=20000000)
    result=np.empty((len(a),len(b)),'u1')
    native().forward(len(a),len(b),b.shape[1],a.ctypes.data,b.ctypes.data,result.ctypes.data)
    return result


def simple(x,y):
    m=np.zeros((24,26),'u1')
    m[:,1]=np.arange(24)
    m[1:,0]=1
    routes=np.asarray(x)//4
    raw=8-(routes[None,:,:]==np.r_[-1,1:24][:,None,None]).sum(2)
    cost=(raw!=np.abs(y)).sum(1)
    return m,cost,min(range(24),key=lambda k:int(cost[k])-int(k==0))


def rebuild(x,y,chains,steps,method,seed,force=False):
    require(1<=chains<=256 and 0<steps<=100000 and method in (0,1,2))
    a=np.ascontiguousarray(x,'u1')
    b=np.ascontiguousarray(np.abs(y),'u1')
    require(1<=len(a)<=32 and a.shape==(len(a),8) and b.shape==(len(a),)and
            a.max()<96 and b.max()<=8)
    bank,cost,pick=simple(x,y)
    stats=np.zeros(5,'u8')
    stop=not force and int(cost[pick])*25<=4*len(x)
    if not stop:
        assignments=np.empty((chains*2,24),'u1')
        value=np.empty(chains*2,'i4')
        native().replay(len(x),chains,steps,method,seed,
                        *(q.ctypes.data for q in (a,b,assignments,value,stats)))
        rows=np.zeros((len(assignments),26),'u1')
        rows[:,0]=np.repeat([2,3],chains)
        for j,row in enumerate(assignments.tolist()):
            index={}
            rows[j,2:]=[index.setdefault(k,len(index))for k in row]
            require(len(index)==4 and all(row.count(l)==6 for l in index))
        bank=np.vstack((bank,rows))
        cost=np.r_[cost,value]
    price=outputs(bank,a)
    require(np.array_equal(cost,np.count_nonzero(price!=b,axis=1)))
    require(np.array_equal(price[cost.argmin()],clean(unpack(bank[cost.argmin()]),a)))
    extra=2*chains*int(not stop)
    work=dict(chains=chains,steps=steps,kind=method,seed=seed,force=force,stop=stop,
              simple=pick,rates=stats.tolist(),proposals=sha(bank.tobytes()),errors=cost.tolist(),
              ticks=a.size*(24+int(stats[0])+3*extra))
    return bank,cost,work


def adjust(loss):
    v=loss.copy()
    v[:24]-=4
    v[0]-=1
    return v


def posterior(m,e,temp=.8):
    shifted=adjust(e)
    keep={}
    for j,a in enumerate(m):
        keep.setdefault(a.tobytes(),j)
    idx=sorted(keep.values(),key=lambda j:(shifted[j],m[j].tobytes()))
    p=np.exp((shifted[idx[0]]-shifted[idx])/temp)
    return idx,p/p.sum()


@lru_cache(None)
def streets():
    r=np.random.default_rng(63184)
    x=r.integers(96,size=(96,12))
    ids=r.integers(24,size=(96,16))
    gap=r.integers(3,size=ids.shape)
    source=np.maximum.accumulate(np.arange(16)*(r.random(ids.shape)>=.4),axis=1)
    return x,4*np.take_along_axis(ids,source,axis=1)+gap


def moves(v):
    x,y=np.nonzero(np.triu(v[2:,None]!=v[None,2:],1))
    a=np.tile(v,(len(x)+1,1))
    j=np.arange(len(x))
    a[j,x+2]=v[y+2]
    a[j,y+2]=v[x+2]
    a[-1,0]=5-v[0]
    return a


def project(m,e,log):
    ids,weight=posterior(m,e)
    paths=streets()
    def forecast(rows):
        log['ticks']+=len(rows)*sum(x.size for x in paths)
        return np.hstack([outputs(rows,x)for x in paths])
    amount=forecast(m[ids])
    log.update(subset=ids,mass=weight.tolist(),forecast=sha(amount.tobytes()),
               minimum=unpack(m[e.argmin()]))
    # Compute the empirical law by incremental additions to the observed prices.
    j=np.arange(amount.shape[1])
    law=np.zeros((len(j),17))
    for w,row in zip(weight,amount,strict=True):
        law[j,row]+=w
    grid=np.arange(17)
    credit=law@np.maximum(0,4-abs(grid[:,None]-grid))
    def assess(rows):
        return credit[j,rows].sum(1)
    scores=assess(amount)
    start=int(scores.argmax())
    # Direct switched-domain calculation checks the optimum.
    vector=np.maximum(0,4-np.abs(amount.astype('i8')-amount[start])).sum(1)
    require(abs(scores[start]-vector@weight)<1.e-9)
    spec=unpack(m[ids[start]])
    log.update(medoid=spec,winner=ids[start],utility=sha(scores.tobytes()))
    best_value=float(scores[start])
    trace=[]
    for seed in ([start,0]if start else [0]):
        v=m[ids[seed]]
        price=float(scores[seed])
        attempts=[]
        if v[0]>=2:
            for _ in range(3):
                bank=moves(v)
                value=assess(forecast(bank))
                idx=int(value.argmax())
                attempts.append([idx,float(value[idx]),sha(value.tobytes())])
                if not value[idx]>price+1.e-9:break
                v=bank[idx]
                price=float(value[idx])
        if price>best_value+1.e-9:
            best_value=price
            spec=unpack(v)
        trace.append([seed,attempts])
    log.update(edits=trace,expected=best_value/(4*len(j)))
    return spec


def replay(x,y,method):
    settings={'consensus':(48,1536,0,63182),'whole':(80,3072,1,63183),
              'library':(1,32768,2,63185,True),'random':(1,65536,2,63186+len(x),True)}
    m,e,log=rebuild(x,y,*settings[method])
    spec=unpack(m[adjust(e).argmin()])if method in ('library','random')else project(m,e,log)
    return spec,log


def check(root,b):
    stats=Counter()
    entries=[]
    for t,z in zip(archive(root,'buy-'+b),archive(root,'base-'+b),strict=True):
        require(t['sha']==z['sha'])
        for n,suffix in ((16,''),(32,'-cold')):
            x,y=t['x'][:n],t['y'][:n]
            table,d,a=simple(x,y)
            for label,i in (('old',0),('simple',a)):
                arm=z['arms'][label+suffix]
                require(arm['s']==unpack(table[i]) and arm['work']==dict(loss=d.tolist(),ticks=192*n))
                stats['simple']+=1
            for label in ('consensus','whole','library','random'):
                arm=z['arms'][label+suffix]
                s,w=replay(x,y,label)
                mismatch=set(w)^set(arm['work'])
                mismatch.update({k for k,v in w.items()if k in arm['work']and arm['work'][k]!=v})
                require(not mismatch,f'{b} {t["g"]} {t["k"]} {n} {label} {mismatch}')
                require(s==arm['s'],'winner')
                peers={'consensus':{'minimum':'minimum','pooled-medoid':'medoid'},'whole':{'whole-minimum':'minimum'}}
                for peer,field in peers.get(label,{}).items():
                    other=z['arms'][peer+suffix]
                    require(w[field]==other['s'] and other['work']==w)
                stats[label]+=1
                stats['stops']+=int(w['stop'])
                stats['trials']+=w['rates'][0]
                stats['models']+=len(w['errors'])
                stats['recorded_ticks']+=w['ticks']
                stats['excess_ticks']+=0 if w['stop']else 2*w['chains']*n*8
                if 'edits'in w:
                    stats['edits']+=sum(len(step) for i,step in w['edits'])
                    stats['changed']+=int(s!=w['medoid'])
                entries.append([t['sha'],n,label,sha(w)])
    return dict(stats=stats,digest=sha(entries))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('buyers',nargs='+')
    a=p.parse_args()
    print(json.dumps({b:check(a.root,b)for b in a.buyers},sort_keys=True,indent=2))
