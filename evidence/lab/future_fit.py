"""Score finite register edits by predicted joint behavior under new continuations."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import os
import numpy as np
from lab.graph import check
from lab.future_pairs import continuations


STATS=('tested','events','invalid','blocked','pairs','futures','edges','full',
       'pruned','new','proposals','largest')


@lru_cache(1)
def native():
    name=os.environ.get('FUTURE_FIT_LIB') or Path(__file__).with_name('_future_fit.so')
    f=ct.CDLL(str(name)).future_fit
    f.argtypes=[ct.c_int]*5+[ct.c_void_p]*4+[ct.c_int]+[ct.c_void_p]*2
    f.restype=ct.c_int
    return f


def evidence(rows,a):
    check(1<=len(rows)<=64 and type(a) is int and 1<=a<=8)
    data=np.zeros((len(rows),34),np.int32)
    for j,(w,y) in enumerate(rows):
        check(type(y) is int and y in (0,1) and 1<=len(w)<=32 and
              all(type(x) is int and 0<=x<a for x in w))
        data[j,:len(w)+2]=[len(w),y,*w]
    return data


def costs(a,rows,future,pair,mask,term='both'):
    n=len(rows)
    check(mask.shape==pair.shape==(n,n) and mask.dtype==np.bool_)
    check(future.shape==(n,a*(a+1)) and term in ('both','future','pair'))
    check(all(np.all((x>=0)&(x<=1)) for x in (future,pair)))
    paid={tuple(w) for w,y in rows}
    q=continuations(a)
    novel=np.asarray([[tuple(w)+s not in paid for s in q] for w,y in rows])
    eligible=np.tril(mask,-1)
    p=(1-2*pair.astype('d'))*eligible/max(1,int(eligible.sum()))
    b=(2*future.astype('d')-1)*novel/max(1,int(novel.sum()))
    if term=='pair':
        b.fill(0)
    if term=='future':
        p.fill(0)
    return p,b


def validate(n,a,advantages):
    p,b=[np.ascontiguousarray(x,np.float64) for x in advantages]
    check(p.shape==(n,n) and b.shape==(n,a*(a+1)))
    check(not np.triu(p).any())
    check(np.isfinite(p).all() and np.isfinite(b).all() and
          (abs(p)<=1).all() and (abs(b)<=1).all())
    return p,b


def generate(a,rows,advantages,states=4,width=48,alternate=False):
    check(type(states) is int and 1<=states<=8 and type(width) is int and 1<=width<=512)
    check(type(alternate) is bool)
    data=evidence(rows,a)
    n=len(rows)
    p,b=validate(n,a,advantages)
    # Complete assignments can occur only at a multiple of the alphabet size.
    count=states*width*states
    rec=np.empty((count,states*a+1),np.int32)
    scores=np.empty(count,np.float64)
    stats=np.zeros(len(STATS),np.int64)
    k=native()(n,a,states,width,alternate,data.ctypes.data,p.ctypes.data,b.ctypes.data,
               stats.ctypes.data,count,rec.ctypes.data,scores.ctypes.data)
    check(0<=k<=count and np.isfinite(scores[:k]).all())
    result=[d[1:1+a*d[0]].tolist() for d in rec[:k]]
    bill=dict(zip(STATS,stats.tolist(),strict=True))
    check(k==bill['full'] and bill['tested']==1+bill['proposals'])
    return result,scores[:k].copy(),bill


def values(a,rows,tables):
    """Direct vector check of complete candidates and their fitted heads."""
    evidence(rows,a)
    check(0<len(tables))
    n=len(tables)
    k=max(len(t)//a for t in tables)
    op=np.zeros((n,k*a),np.int32)
    for i,t in enumerate(tables):
        check(all(type(x) is int for x in t))
        check(len(t)%a==0 and len(t)>0 and min(t)>=0 and max(t)<len(t)//a)
        op[i,:len(t)]=t
    index=np.arange(n)
    def walk(w):
        s=np.zeros(n,dtype=np.int32)
        for x in w:
            s=op[index,s*a+x]
        return s
    endpoints=np.stack([walk(w) for w,y in rows],axis=1)
    y=np.asarray([y for w,y in rows])
    head=np.full((n,k),int(y.sum()*2>len(rows)),np.int8)
    head[index[:,None],endpoints]=y
    check((head[index[:,None],endpoints]==y).all())
    return op,head,endpoints


def rerank(a,rows,tables,advantages):
    p,b=validate(len(rows),a,advantages)
    op,head,dest=values(a,rows,tables)
    ix=np.arange(len(tables))[:,None]
    join=((dest[:,:,None]==dest[:,None,:])*p[None]).sum((1,2))
    suffix=0
    for j,q in enumerate(continuations(a)):
        s=dest
        for e in q:
            s=op[ix,s*a+e]
        suffix=suffix+((2*head[ix,s]-1)*b[None,:,j]).sum(1)
    return join+suffix
