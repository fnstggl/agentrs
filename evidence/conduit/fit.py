"""Fresh fits. This path gets an ordered prefix and fixed search settings only."""
import ctypes as ct
from functools import lru_cache
import sys
import numpy as np
from .port import columns,FULL
from .records import read,archive,measure,require,digest,canonical,CACHE
from .compile import emit

METHODS=('old','single','library','tree','random','search')
NAMES=('error','trials','improved','accepted')
TRIALS=1<<21


@lru_cache(None)
def native():
    lib=ct.CDLL(str(CACHE/'search.so'))
    ptr=ct.POINTER(ct.c_int)
    lib.search.argtypes=[ptr,ptr]+[ct.c_int]*6+[ptr,ptr]
    lib.search.restype=None
    return lib


def search(x,y,method,trials=TRIALS,seed=3271):
    n=len(x)
    a=np.asarray(x,dtype=np.int32)
    b=np.asarray(y,dtype=np.int32)
    require(1<=n<=32 and a.shape==b.shape==(n,8) and a.min()>=0 and a.max()<=FULL
            and b.min()>=0 and b.max()<=1,'shape')
    lo,hi=1,2
    if np.any(b[:,0]!=b[0,0]):
        hi=1
    if np.any((a==FULL)&(b==b[0,0])):
        lo=2
    require(lo<=hi,'contradictory structural evidence')
    z=(ct.c_int*31)()
    w=(ct.c_int*4)()
    native().search((ct.c_int*a.size)(*a.ravel()),(ct.c_int*b.size)(*b.ravel()),
                    n,lo,hi,trials,method,seed,z,w)
    return [z[0],z[1:]],dict(zip(NAMES,w),timings=[lo,hi],seed=seed)


def cart(a,b):
    # Store incremental splits in a mutable list. Only the winning split is expanded.
    root=[0]
    todo=[(root,0,np.arange(len(b)),0)]
    examined=splits=0
    while todo:
        leaf,index,rows,depth=todo.pop(0)
        n=len(rows)
        t=b[rows]
        pos=int(t.sum())
        leaf[index]=int(2*pos>n)
        if splits>=24 or depth>=8 or pos in (0,n) or n<4:
            continue
        u=a[rows]
        cnt=u.sum(0)
        hit=t@u
        valid=(cnt>=2)&(cnt<=n-2)
        gain=(n*hit-pos*cnt)**2/np.maximum(1,cnt*(n-cnt))
        j=int((gain*valid).argmax())
        examined+=a.shape[1]
        if not valid[j] or gain[j]<=0:
            continue
        splits+=1
        node=leaf[index]=[j,0,0]
        for i in (1,2):
            todo.append((node,i,rows[u[:,j]==2-i],depth+1))
    return [3,root[0]],dict(splits=splits,examined=examined)


def single(x,y):
    a=columns(x)[:,:30]
    b=np.asarray(y).ravel()
    miss=(a!=(b^b[0])[:,None]).sum(0)
    j=int(miss.argmin())
    return [0,[j]],dict(singles=30,error=int(miss[j]))


def infer(x,y,method):
    if method=='old':
        return [0,[0]],dict(singles=1)
    if method=='tree':
        b=np.asarray(y).ravel()
        return cart(columns(x),b^b[0])
    p,w=single(x,y)
    if method=='single' or not w['error']:
        return p,w
    if method=='routes':
        from .review.design import solve_counted
        z,c=solve_counted(x,y)
        return z,dict(singles=30,route=c)
    if method=='library':
        z,c=search(x,y,0,512)
        c.update(singles=30,single_error=w['error'])
        if c['error']>=w['error']:
            c['error']=w['error']
            return p,c
        return z,c
    z,c=search(x,y,{'random':1,'search':2}[method])
    return z,dict(c,singles=30)


def release(x,y,m):
    spec,w=infer(x,y,m)
    return dict(emit(spec),work=w,prefix=digest(canonical([x,y])))


def unit(t,methods):
    arms={}
    require(t['sha']==digest(canonical([t['x'],t['y']])),'raw tape')
    for m in methods:
        for n,key in ((16,m),(32,m+'-cold')):
            v,c=measure(release,t['x'][:n],t['y'][:n],m)
            arms[key]=dict(v,cost=c)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


def run(name):
    t=read('buy-'+name)
    methods=METHODS+(('routes',) if name=='design' else ())
    archive('fit-'+name,lambda g,k:unit(t[g,k],methods))


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
