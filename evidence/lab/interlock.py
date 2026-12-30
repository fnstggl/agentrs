"""One-register D01 synthesis. The only inputs are six binary contacts per frame."""
from functools import lru_cache
from itertools import permutations
import numpy as np
from .graph import Program, check


@lru_cache(None)
def all_programs():
    # -1 means project the current contact without any state.
    rows = [(0,0,0,i,-1,-1,-1) for i in range(6)]
    for a,b,c,d in permutations(range(6),4):
        for p in range(4):
            if p!=3 and a>b:
                continue  # symmetric predicate
            for transition in range(3):
                for final in range(3):
                    rows.append((a,b,c,d,p,transition,final))
    a = np.array(rows,dtype=np.int16)
    a.flags.writeable=False
    return a


def simulate(programs,words):
    """Common accelerated interpreter during induction. No strings in the output head."""
    a,b,c,d,p,t,h=np.asarray(programs).T
    bits = np.asarray(words,dtype=np.uint8).T
    q = np.zeros((len(programs),len(words)),dtype=np.uint8)
    def bit(i):
        return (x[None,:]>>i[:,None]) & 1
    for x in bits[:-1]:
        u,v,gate=bit(a),bit(b),bit(c)
        pred = np.choose(p.clip(0)[:,None],(u^v,u&v,u|v,u&(1-v)))
        q = np.where(t[:,None]==0,np.where(gate,pred,q),
                     np.where(gate,0,np.where(t[:,None]==1,q^pred,q|pred)))
    x = bits[-1]
    y = bit(d)
    return np.where(h[:,None]<0,y,np.choose(h.clip(0)[:,None],(y^q,y|q,y&(1-q)))).astype(np.uint8)


def compile_vm(spec, intervention='intact'):
    a,b,c,d,p,t,h=map(int,spec)
    check(intervention in ('intact','cut','sham'))
    ops = []
    def node(*args):
        ops.append(list(args))
        return len(ops)-1
    inp = node('input')
    def read(i):
        return node('gather',inp,[(u>>i)&1 for u in range(64)])
    out=read(d)
    if p<0:
        return Program(dict(initial=[],nodes=ops,out=out)).dump()
    check(len({a,b,c,d})==4 and all(0<=x<6 for x in (a,b,c,d)))
    zero,one=node('constant',0),node('constant',1)
    def mux(test,x,y):
        return node('select',node('compare',test,one),x,y)
    def op(k,x,y):
        if k==0:
            return node('select',node('compare',x,y),zero,one)
        if k==1:
            return mux(x,y,zero)
        if k==2:
            return mux(x,one,y)
        check(k==3)
        return mux(y,zero,x)
    u,v,gate = read(a),read(b),read(c)
    # Cut one operand before the delayed write. Sham duplicates its read.
    if intervention!='intact':
        v = read(a if intervention=='cut' else b)
    z = op(p,u,v)
    q = node('read',0)
    future = mux(gate,z,q) if t==0 else mux(gate,zero,op(0 if t==1 else 2,q,z))
    node('write',0,future)
    pred = op((0,2,3)[h],out,q)
    return Program(dict(initial=[0],nodes=ops,out=pred)).dump()


def refit(obs,y):
    return tuple(int(2*int(y[obs==i].sum())>int((obs==i).sum())) for i in (0,1))


def scores(pred, y):
    """All four restricted heads. Returns loss and the selected two bits."""
    y = np.asarray(y,dtype=np.int16)
    counts = pred.sum(1,dtype=np.int32)
    hits = pred @ y
    n = y.sum()
    first = 2*(n-hits)>len(y)-counts
    second = 2*hits>counts
    err = np.minimum(n-hits,len(y)-counts-n+hits)+np.minimum(hits,counts-hits)
    return err, np.column_stack((first,second)).astype(np.uint8)
