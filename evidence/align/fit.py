"""Only the purchased noisy prefix reaches induction."""
import ctypes as ct
from functools import lru_cache
import sys
import numpy as np
from .port import history
from .compile import emit
from .records import read,require,archive,measure,digest,canonical,CACHE

SEARCH={'library':(12007,-1,1,2048),'random':(98194,0,6,4096),
        'smooth':(215782,1,6,4096),'support':(215782,2,6,4096)}
BASE=('old','keys',*SEARCH)
CHALLENGE=('rival','identity')


@lru_cache(None)
def native():
    fn=ct.CDLL(str(CACHE/'search.so')).optimize
    i,p=ct.c_int,ct.c_void_p
    fn.argtypes=[i,p,p,i,i,i,i,p]
    fn.restype=None
    return fn


def stats(f,y):
    y=np.array(y)
    h=1 if (f*y).sum()>=0 else -1
    u=np.abs(h*f-y)
    return [int((u*u).sum()),int((u>1).sum()),int(np.maximum(0,u-1).sum())]


def infer(x,y,m):
    history(x,y)
    require(len(x)>0,'empty')
    if m in CHALLENGE:
        from .review.rival import solve
        return solve(x,y)
    if m=='old':
        return [0,[]],{}
    a=np.ascontiguousarray(x,np.int32)
    b=np.ascontiguousarray(y,np.int32)
    keys=[stats((a==j).astype(int),b) for j in range(10)]
    best=min(range(10),key=lambda j:(keys[j][1]>0,keys[j][0]))
    if m=='keys' or not keys[best][1]:
        return [best,[]],dict(keys=keys)
    args=SEARCH[m]
    z=np.empty((2*args[2],14),np.int32)
    native()(len(a),a.ctypes.data,b.ctypes.data,*args,z.ctypes.data)
    rows=z.tolist()
    def rank(r):
        sq,bad,excess=r[9:12]
        if m=='support':
            return (bad>0,sq+12*excess)
        return (sq,)
    j=min(range(len(rows)),key=lambda j:rank(rows[j]))
    v=rows[j]
    return [[v[0]]*8,v[1:9]],dict(keys=keys,terminal=rows,chosen=j,
                                proposed=args[2]*args[3]*2)


def release(x,y,m):
    s,log=infer(x,y,m)
    return dict(emit(s),work=log,prefix=digest(canonical([x,y])))


def unit(t,methods):
    require(t['sha']==digest(canonical([t['x'],t['y']])),'record')
    arms={}
    for n,s in ((16,''),(32,'-cold')):
        for m in methods:
            v,c=measure(release,t['x'][:n],t['y'][:n],m)
            if m=='identity':
                require(all(arms['rival'+s][k]==w for k,w in v.items()),'rebuild')
            arms[m+s]=dict(v,cost=c)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


if __name__=='__main__':
    stage=sys.argv[1]
    methods={'base':BASE,'challenge':CHALLENGE}[stage]
    for name in sys.argv[2:]:
        t=read('buy-'+name)
        archive(stage+'-'+name,lambda g,k:unit(t[g,k],methods))
