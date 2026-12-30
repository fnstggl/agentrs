"""Compile signal tests into delayed D01 registers, with a restricted linear readout."""
from functools import lru_cache
import numpy as np
from bookflow.compile import Emitter
from .graph import Program,check
from .integer_batch import run


@lru_cache(maxsize=12)
def sensor(i):
    return tuple((x>>i)&1 for x in range(4096))


def assemble(terms):
    check(1<=len(terms)<=16)
    e=Emitter()
    x=e.node('input')
    zero=e.literal(0)
    one=e.literal(1)
    def bit(i):
        return e.gather(x,sensor(i))
    out=zero
    for j,(kind,a,b,c) in enumerate(terms):
        check(kind in ('plain','select','store') and
              all(type(i) is int and 0<=i<12 for i in (a,b,c)) and len({a,b,c})==3)
        src=bit(a)
        if kind=='select':
            src=e.choose(e.eq(bit(b),one),src,bit(c))
        if kind=='store':
            i=e.cell(0)
            nxt=e.choose(e.eq(bit(b),one),src,e.read(i))
            e.write(i,nxt)
            src=e.choose(e.eq(bit(c),one),nxt,zero)
        out=e.add(out,e.node('affine',src,1<<j,0))
    return e.finish(out)


def fixed(kind,triples):
    return tuple((kind,*w) for w in triples)


def raw_flags():
    return tuple(('plain',j,(j+1)%12,(j+2)%12) for j in range(12))


def matrix(vm,k,words):
    check(type(k) is int and 1<=k<=16)
    check(all(type(w) in (tuple,list) and len(w)>0 and all(type(x) is int and 0<=x<4096 for x in w)
              for w in words))
    codes=run(vm,np.array(words))[:,-1]
    check(np.all((codes>=0)&(codes<(1<<k))))
    return ((codes[:,None]>>np.arange(k))&1).astype(float)


def normalize(rows):
    check(len(rows)>=2 and tuple(rows[0][0])==(0,)*4 and tuple(rows[1][0])==(4095,)*4)
    check(all(type(y) is int and 0<=y<=8 and len(w)==4 for w,y in rows))
    ys=np.array([n for _,n in rows],float)
    check(ys[0] in (0,8) and ys[1]==8-ys[0])
    return (8-ys,1) if ys[0] else (ys,0)


def ridge(x,y):
    """Constrained ridge fit. Vectorized over optional leading proposal axes."""
    k=x.shape[-1]
    xt=x.swapaxes(-1,-2)
    a=xt@x+np.eye(k)
    b=xt@y+8/k
    sol=np.linalg.solve(a,np.stack((b,np.ones_like(b)),axis=-1))
    w,z=sol[...,0],sol[...,1]
    return w+z*((8-w.sum(axis=-1,keepdims=True))/z.sum(axis=-1,keepdims=True))


def refit(raw,k,rows):
    vm=Program.load(raw)
    check(vm.dump()==raw)
    y,flip=normalize(rows)
    x=matrix(vm,k,[w for w,_ in rows])
    return ridge(x,y),flip


def round_count(total):
    # Stabilize numerical ties at half a unit on the same 1e-10 lattice.
    return np.floor(np.clip(np.round(total,10),0,8)+0.5).astype(np.int64)


def infer(raw,head,words):
    w,flip=head
    x=matrix(Program.load(raw),len(w),words)
    result=round_count(x@w)
    return 8-result if flip else result
