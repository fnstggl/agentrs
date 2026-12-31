"""Replay a fixed catalog, cache its entries, or accumulate signed residual costs."""
import ctypes as ct
from functools import lru_cache
import sys
import numpy as np
from . import fit,grade,host
from .port import history
from .compile import emit
from .records import (read,measure,require,archive,total,eligible,canonical,digest,CACHE)

TIMES=(4,8,16,32)
METHODS=('fresh','cache','increment','final','early')


@lru_cache(None)
def native():
    lib=ct.CDLL(str(CACHE/'service.so'))
    p=ct.c_void_p
    lib.create.argtypes=[p]
    lib.extend.argtypes=[ct.c_int,p,p,p,p]
    lib.create.restype=lib.extend.restype=None
    return lib


def decide(x,y,data,m):
    history(x,y)
    if m=='early':
        return emit([0,[]]),b'',{}
    a=np.ascontiguousarray(x,np.int32)
    b=np.ascontiguousarray(y,np.int32)
    keys=[fit.stats((a==j).astype(int),b) for j in range(10)]
    j=min(range(10),key=lambda i:(keys[i][1]>0,keys[i][0]))
    if not keys[j][1]:
        return emit([j,[]]),b'',dict(keys=keys)
    if len(data):
        refs=np.frombuffer(data,dtype='<i4',count=2048*8).reshape(2048,8)
    else:
        refs=np.empty((2048,8),np.int32)
        native().create(refs.ctypes.data)
    seen=0
    if len(data)>65536:
        seen=int.from_bytes(data[65536:65540],'little')
        require(data[65540:65572].hex()==digest(canonical([x[:seen],y[:seen]])),'prefix')
        z=np.frombuffer(data,dtype='<i4',offset=65572).reshape(4096,2).copy()
    else:
        z=np.zeros((4096,2),np.int32)
    require(0<=seen<len(x),'start')
    native().extend(len(x)-seen,a[seen:].ctypes.data,b[seen:].ctypes.data,
                    refs.ctypes.data,z.ctypes.data)
    i=int(z.min(axis=1).argmin())
    s=[[i//2048]*8,refs[i%2048].tolist()]
    packet=refs.tobytes() if m in ('cache','increment') else b''
    if m=='increment':
        packet+=len(x).to_bytes(4,'little')+bytes.fromhex(digest(canonical([x,y])))+z.tobytes()
    return emit(s),packet,dict(keys=keys,start=seen,used=len(x)-seen,index=i,
                 scores=z[i].tolist(),totals=digest(z.tobytes()),catalog=digest(refs.tobytes()))


def unit(t,base):
    methods={}
    for m in METHODS:
        state=b''
        calls={}
        fees=[]
        for n in ((0,1,2) if m=='early' else (32,) if m=='final' else TIMES):
            x,y=t['x'][:n],t['y'][:n]
            (z,new,log),c=measure(decide,x,y,state,m)
            fees.append(c)
            calls[n]=dict(z,work=log,pre=digest(state),post=digest(new),storage=len(new),
                          prefix=digest(canonical([x,y])),cost=total(*fees),build=c)
            state=new
            if n in (16,32):
                require(z['raw']==base['arms']['library'+('-cold' if n==32 else '')]['raw'],
                        'original catalog')
        methods[m]=calls
    for n in TIMES:
        require(len({(v[n]['raw'],v[n]['work'].get('totals')) for v in methods.values()
                     if n in v})==1,'service parity')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],methods=methods)


def grade_unit(t,z):
    g,k=t['g'],t['k']
    require(z['sha']==t['sha'],'link')
    goal=host.goals(g)
    gold=host.gold(*host.device(g,k),goal)
    arms={}
    for m,items in z['methods'].items():
        fees=[]
        caps={}
        for n in sorted(map(int,items)):
            v=items[str(n)]
            q=grade.one(t,v,n,goal,gold)
            fees.append(q['fee'])
            c=total(v['cost'],*fees)
            if not eligible(c):
                q.update(ok=False,q=0.)
            caps[n]=dict(q,moves=14*n,cumulative=c)
        arms[m]=caps
    return dict(g=g,k=k,sha=t['sha'],arms=arms)


if __name__=='__main__':
    t=read('buy-count')
    if sys.argv[1]=='fit':
        rows=read('base-count')
        archive('service',lambda g,k:unit(t[g,k],rows[g,k]))
    elif sys.argv[1]=='grade':
        rows=read('service')
        archive('grade-service',lambda g,k:grade_unit(t[g,k],rows[g,k]))
    else:
        raise ValueError('stage')
