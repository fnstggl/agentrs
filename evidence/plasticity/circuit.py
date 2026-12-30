"""Recurrent integer graph editing under explicit work budgets."""
import ctypes as ct
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lab.graph import Program

N,W,L,K,S=8,24,13,5,12
lib=ct.CDLL(str(Path(__file__).with_name('grow.so')))
p=ct.c_void_p
i=ct.c_int
lib.forecasts.argtypes=[p,p,i,i,p]
lib.forecasts.restype=None
lib.step.argtypes=[p,i,p,i,i,i,ct.c_uint,p,p,p,p]
lib.step.restype=i
uniform=np.ones((4,5))*.2

def validate(g):
    assert g.shape[-1:]==(W,) and g.dtype==np.int32
    op=g[...,::3]
    assert (op>=0).all() and (op<5).all()
    for j in (1,2):
        u=g[...,j::3]
        assert (((0<=u)&(u<np.arange(K,K+N)))|((L<=u)&(u<2*L))).all()

def ptr(x):
    assert x.flags.c_contiguous
    return x.ctypes.data

def run(g,x):
    g=np.ascontiguousarray(g,np.int32)
    validate(g)
    x=np.ascontiguousarray(x,np.int32)
    assert x.ndim==2 and 0<=x.min()<=x.max()<=8 and g.ndim==1
    y=np.empty_like(x)
    lib.forecasts(ptr(g),ptr(x),*x.shape,ptr(y))
    return y

def evolve(parent,x,y,trials,seed,weights=uniform):
    history=np.ascontiguousarray(np.stack([x,y],axis=2),np.int32)
    assert history.ndim==3 and 0<=history.min()<=history.max()<=8 and 12<=trials<=500000
    assert len(x)*x.shape[1]<100000
    w=np.ascontiguousarray(weights,np.float64)
    assert w.shape==(4,5) and (w>=0).all() and np.allclose(w.sum(1),1)
    memory=np.zeros((0,W),np.int32) if parent is None else np.ascontiguousarray(parent,np.int32)
    assert memory.ndim==2 and len(memory)<=S
    validate(memory)
    out=np.empty((S,W),np.int32)
    meta=np.empty((S,5),np.int32)
    bill=np.zeros(13,np.int32)
    count=lib.step(ptr(memory),len(memory),ptr(history),len(x),x.shape[1],trials,seed,
                   ptr(w),ptr(out),ptr(meta),ptr(bill))
    assert 0<count<=S and bill[:6].sum()==trials
    validate(out[:count])
    return out[:count],meta[:count],bill

def sign_fit(y,f):
    score=lambda z:np.abs(y-z).sum()+2*(y!=z).sum()
    return 1 if score(f)<=score(8-f) else -1

def evaluate(g,x,y,z):
    s=sign_fit(y,run(g,x))
    f=run(g,z)
    return f if s==1 else 8-f

def compile_vm(g,sign,mode='intact'):
    g=np.array(g,np.int32)
    validate(g)
    assert sign in (-1,1)
    used={L-1}
    pending=[L-1]
    delayed=set()
    while pending:
        k=pending.pop()
        if k<K:continue
        for wire in g[3*(k-K)+1:3*(k-K)+3]:
            if wire>=L:delayed.add(int(wire)%L)
            if wire%L not in used:
                pending.append(int(wire)%L)
                used.add(int(wire)%L)
    nodes=[]
    def emit(*args):
        nodes.append(list(args))
        return len(nodes)-1
    cur={0:emit('input')}
    cur.update({q:emit('constant',v) for q,v in enumerate((0,1,4,8),1)})
    if mode=='sham':
        emit('combine',cur[0],cur[1])
    slots={v:i for i,v in enumerate(sorted(delayed))}
    past={v:emit('read',j) for v,j in slots.items()}
    def lookup(i):
        if i<L:return cur[i]
        return cur[1] if mode=='cut' else past[i-L]
    # Lower each arithmetic instruction independently. No training or sequence table.
    for j in sorted(used):
        if j<K:continue
        op,a,b=map(int,g[3*(j-K):3*(j-K)+3])
        ix=emit('combine',emit('affine',lookup(a),9,0),lookup(b))
        table=[(min(x,y),max(x,y),min(8,x+y),max(0,x-y),(x+y)//2)[op]
                for x in range(9) for y in range(9)]
        cur[j]=emit('gather',ix,table)
    for v,s in slots.items():
        emit('write',s,cur[v])
    out=emit('affine',cur[L-1],int(sign),0 if sign==1 else 8)
    return Program(dict(nodes=nodes,initial=[0]*len(slots),out=out)).dump()
