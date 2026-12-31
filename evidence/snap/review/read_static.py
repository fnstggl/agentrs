"""Recreate random geometry streams, color optimization and final ranking."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import argparse
import ctypes as C
import json
import math
import os
import numpy as np
if __package__:
    from .read_world import HERE,FIRST,archive,require,sha
    from .read_tape import FIXED
    from .read_active import decode,divider,profiled
else:
    from read_world import HERE,FIRST,archive,require,sha
    from read_tape import FIXED
    from read_active import decode,divider,profiled


@lru_cache(None)
def native():
    lib=C.CDLL(os.environ['SNAP_STATIC_READ'])
    lib.stream.argtypes=[C.c_int,C.c_int,C.c_void_p]
    lib.stream.restype=C.c_int
    lib.assess.argtypes=[C.c_int,C.c_void_p,C.c_int]+[C.c_void_p]*4
    lib.assess.restype=None
    return lib


@lru_cache(None)
def library(seed,count):
    v=np.empty((64,count,8),dtype='u1')
    attempts=native().stream(seed,64*count,v.ctypes.data)
    require(np.all(v[:,:,0]==0) and np.all(v[:,:,1:]>v[:,:,:-1]))
    return v,attempts,sha(v.tobytes())


def fitted(x,y,arm,m,full):
    n=len(x)
    seed,count=(13827,128)if m=='library' else (990871+n,1024)
    samples,attempts,digest=library(seed,count)
    u=arm['work']
    require(u['errors'] and u['index'] in range(65))
    require(u==dict(seed=seed,count=count,chains=32,style=2,stop=False,force=True,accepted=0,
           cases=64*count,ticks=4*n*(64*count+65),sites=attempts,dividers=15,index=u['index'],
           proposals=u['proposals'],errors=u['errors']))
    rule,loss=divider(x,y)
    cost=np.asarray(u['errors'])
    require(cost.shape==(65,)and cost[0]==loss)
    adjusted=cost.copy()
    adjusted[0]-=4
    j=int(adjusted.argmin())
    require(j==u['index'])
    spec=arm['s']
    if j==0:
        require(spec==rule)
    else:
        require(spec[1]==16*((j-1)%2))
        locations=[q for q,c in spec[2]]
        require(np.any((samples[j-1]==locations).all(axis=1)))
    require(profiled(spec,x,y)[0]==cost[j])
    if full:
        bank=np.zeros((65,18),dtype='<i4')
        bank[0,0]=rule[0]
        best=np.empty(64,dtype='<i4')
        p,q=np.ascontiguousarray(x,dtype='<i4'),np.ascontiguousarray(y,dtype='<i4')
        require(p.shape==q.shape==(n,4)and p.min()>=0 and p.max()<256 and q.min()>=0 and q.max()<2)
        native().assess(count,samples.ctypes.data,p.size,p.ctypes.data,q.ctypes.data,
                        bank[1:].ctypes.data,best.ctypes.data)
        require(best.tolist()==cost[1:].tolist())
        require(u['proposals']==sha(bank.tobytes())and decode(bank[j].tolist())==spec)
    return [digest,attempts,u['proposals'],j]


def conditional(x,y,arms,tag,m):
    plan=m=='whole'
    root=arms[m+tag]
    u=root['work']
    z=arms[('whole-minimum'if plan else'minimum')+tag]
    require(z['work']==u and z['s']==u['minimum'])
    if not plan:
        require(arms['identity'+tag]['work']==u)
    chains,count=(48,1536) if plan else (32,1024)
    t=len(x)*4
    rule,loss=divider(x,y)
    stop=bool(not plan and loss<=int(.05*t+3*math.sqrt(t*.05*.95)))
    length=1 if stop else 1+2*chains
    err=u['errors']
    require(len(err)==length and err[0]==loss and all(0<=v<=t//2 for v in err))
    require(u['stop']==stop and u['style']==int(plan) and u['force']==plan)
    require(u['seed']==372453+int(plan) and u['dividers']==15)
    require(u['count']==count and u['chains']==chains)
    require(u['cases']==(length-1)*count and u['ticks']==t*(u['cases']+length))
    require(u['sites']>=(length-1)*7 and 0<=u['accepted']<=(length-1)*(count-1))
    ids=u['candidates']
    require(len(ids)==len(set(ids)) and 0 in ids and all(0<=k<length for k in ids))
    cost=np.array(err)
    cost[0]-=4
    require(u['first']==ids[0] and cost[ids[0]]==min(cost) and np.all(np.diff(cost[ids])>=0))
    require(u['index']==ids[np.argmin(u['risk'])] and len(ids)==len(u['risk']))
    require(u['forecasts']==len(ids)*(768+t))
    for obj,index in [(root,u['index']),(z,u['first'])]:
        spec=obj['s']
        require(profiled(spec,x,y,free=plan)[0]==err[index])
        if not index:
            require(spec==rule)
        else:
            require(spec[0]==0 and len(spec[2])==8)
            if not plan:
                require(spec[1]==16*((index-1)%2))
    return int(stop)


def check(root,b,all_rows):
    stats=Counter()
    receipts=[]
    streams={}
    tapes=archive(root,'buy-'+b)
    records=archive(root,'base-'+b)
    for t,r in zip(tapes,records,strict=True):
        require(t['sha']==r['sha'])
        arms=r['arms']
        for n,tag in ((16,''),(32,'-cold')):
            x=np.asarray(t['x'][:n])
            y=np.asarray(t['y'][:n])
            div,loss=divider(x,y)
            require(arms['divider'+tag]['s']==div and arms['old'+tag]['s']==[8,0,[]])
            require(arms['divider'+tag]['work']==dict(dividers=15,loss=[
                profiled([j,0,[]],x,y)[0]for j in range(1,16)]))
            full=all_rows or t['g']==FIRST
            for m in ('library','random'):
                row=fitted(x,y,arms[m+tag],m,full)
                key='library' if m=='library' else m+str(n)
                require(streams.setdefault(key,row[:2])==row[:2])
                receipts.append([t['sha'],n,m,full,*row])
                stats['selected']+=1
                stats['reconstructed']+=int(full)
                stats['full_geometries']+=int(full)*arms[m+tag]['work']['cases']
            for m in ('consensus','whole'):
                stats['stopped']+=conditional(x,y,arms,tag,m)
                stats['coolings']+=1
    return dict(stats=stats,streams=streams,sha=sha(receipts))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--all',action='store_true')
    p.add_argument('buyers',nargs='*',default=FIXED)
    a=p.parse_args()
    print(json.dumps({b:check(a.root,b,a.all)for b in a.buyers},sort_keys=True,indent=2))
