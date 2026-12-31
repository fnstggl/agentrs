"""Build and score subsets of intermediate connections without consulting the host."""
import ctypes as ct
import numpy as np
from functools import lru_cache
from .records import CACHE,require
from .compile import emit,FLAG,UNION,ADD,DROP
from .port import PAIRS
from bookflow.compile import Emitter
from .records import digest


@lru_cache(None)
def native():
    lib=ct.CDLL(str(CACHE/'partial.so'))
    i,p=ct.c_int,ct.c_void_p
    lib.propose5.argtypes=[i,i,p,p,i,p]
    lib.subsets.argtypes=[i,i,p,i,p,i,p]
    lib.propose5.restype=lib.subsets.restype=None
    return lib


def candidate(x,y,seed):
    a,b=[np.ascontiguousarray(v,np.int32) for v in (x,y)]
    require(a.shape==b.shape and a.ndim==2 and len(a)>=2 and a.min()>=0 and
            a.max()<20 and b.min()>=0 and b.max()<=1,'practice')
    out=np.zeros(22,np.int32)
    native().propose5(*a.shape,a.ctypes.data,b.ctypes.data,seed,out.ctypes.data)
    return [int(out[0]),out[1:21].tolist()],int(out[21])


def evaluate(spec,x):
    m,p=spec
    d=5 if len(p)==20 else 6
    a=np.ascontiguousarray(x,np.int32)
    q=np.asarray(p,np.int32)
    require(m in (2,3) and sorted(p)==list(range(d*(d-1))) and a.ndim==2 and
            a.min()>=0 and a.max()<len(p),'layout')
    out=np.empty((1<<d,*a.shape),np.uint8)
    native().subsets(*a.shape,a.ctypes.data,d,q.ctypes.data,m,out.ctypes.data)
    return out


def issue(spec,equalize=False):
    if len(spec)==2 and spec[0]!=8:
        return emit(spec)
    c=Emitter()
    x=c.node('input')
    z,one=c.literal(0),c.literal(1)
    if spec==[8,[]]:
        out=z
    else:
        m,p,mask=spec
        require(m in (6,7) and sorted(p)==list(range(30)) and type(mask) is int and 0<=mask<64,
                'intermediate slots')
        cells=c.bank([0]*6)
        a=c.gather(x,[PAIRS[i][0] for i in p])
        b=c.gather(x,[PAIRS[i][1] for i in p])
        pre=c.node('affine',a,64,0)
        rhs=c.load(cells,b)
        out=c.gather(c.add(pre,rhs),FLAG)
        conflict=c.eq(out,one)
        # Tables encode bit operations. A disabled item transmits no relation.
        right=[v if (mask>>(j//64))&1 else 1<<(j//64) for j,v in enumerate(ADD)]
        left=[v if (mask>>(j//64))&1 else 0 for j,v in enumerate(FLAG)]
        new=c.gather(c.add(c.node('affine',b,64,0),rhs),right)
        post=c.node('affine',new,64,0)
        cleared=c.gather(c.add(pre,new),DROP)
        clean_post=c.node('affine',cleared,64,0)
        for i,cell in enumerate(cells):
            old=c.read(cell)
            col=c.add(pre,old)
            src=c.eq(a,c.literal(i))
            incoming=c.eq(c.choose(src,one,c.gather(col,left)),one)
            adopted=c.choose(incoming,c.gather(c.add(post,old),UNION),old)
            if m==7 or equalize:
                clean=c.gather(col,DROP)
                repaired=c.choose(src,c.gather(c.add(clean_post,clean),UNION),clean)
                if equalize:
                    repaired=c.choose(c.eq(c.literal(m-6),one),repaired,old)
            else:
                repaired=old
            c.write(cell,c.choose(conflict,repaired,adopted))
    vm=c.finish(out)
    raw=vm.dump()
    return dict(spec=spec,sha=digest(raw.encode()),raw=raw,bytes=len(raw),
                charge=len(vm.ops)+sum(len(v[2]) for v in vm.ops if v[0]=='gather'),
                nodes=len(vm.ops),cells=len(vm.initial))


def features(m,bank,y):
    # Quantify counterfactual changes against no propagation and the full
    # update. Neither a true label nor the correct mask is known.
    d=len(bank).bit_length()-1
    active=((np.arange(len(bank))[:,None]>>np.arange(d))&1)
    size=active.mean(1)
    target=np.array(y)^int(np.mean(y[:2])>.5)
    err=bank!=target
    mean=lambda a:a.mean(axis=(1,2))
    loss=mean(err)
    gain=loss[0]-loss
    votes=mean(bank)
    delta=mean(bank!=bank[0])
    off=mean(bank!=bank[-1])
    single=active@gain[1<<np.arange(d)]
    difference=active@(loss[(len(bank)-1)^(1<<np.arange(d))]-loss[-1])
    # Include cross terms for the local features and the uncertainty of the
    # entire fitted program on paid observations.
    f=np.stack((size,size**2,gain,delta,off-off[0],votes-votes[0],
                single,difference,gain-single,gain-difference,
                mean(err[:,:,-6:])[0]-mean(err[:,:,-6:])),1)
    a=np.array([1.,float(m==3),float(len(y)==32),loss[0],loss[-1],gain[-1],
                votes[0],votes[-1],delta[-1]])
    return (f[:,:,None]*a).reshape(len(bank),-1),loss
