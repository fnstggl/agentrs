"""D01 compilation and a three-coordinate, no-intercept calibration."""
import numpy as np
from bookflow.compile import Emitter
from .graph import Program,check
from .integer_batch import run


def build(kind, edges=()):
    e = Emitter()
    t = e.node('input')
    inc = e.gather(t,[1,65]*18)
    if kind in ('Touch','Fuse','Repeat'):
        mem = e.cell(-1)
        if kind=='Repeat':
            left = right = e.gather(t,[i//2 for i in range(36)])
        else:
            check(len(edges)==18 and all(type(i) is int and 0<=i<9 for i in edges))
            left = e.gather(t,[edges[i//2]//3 for i in range(36)])
            right = e.gather(t,[edges[i//2]%3 for i in range(36)])
        test = e.eq(left,e.read(mem))
        inc = e.add(inc,e.choose(test,e.literal(4096),e.literal(0)))
        e.write(mem,e.choose(test,e.literal(-1),right) if kind=='Fuse' else right)
    else:
        check(kind in ('Keep','Flip'))
    total = e.cell()
    value = e.add(e.read(total),inc)
    e.write(total,value)
    return e.finish(value)


def features(raw,words,scalar=False):
    vm = Program.load(raw)
    check(vm.dump()==raw)
    if not words:
        return np.zeros((0,3),np.int64)
    if scalar or len(words)<8:
        a = np.array([vm.run(w)[-1] for w in words])
    else:
        ns = np.array([len(w) for w in words])
        x = np.zeros((len(words),ns.max()),np.int64)
        for i,w in enumerate(words):
            x[i,:len(w)] = w
        a = run(vm,x)[np.arange(len(x)),ns-1]
    z = np.column_stack([a%64,a//64%64,a//4096])
    check((z[:,0]>=1).all() and (z[:,0]<=48).all() and (z[:,1]<=z[:,0]).all())
    check((z[:,2]>=0).all() and (z[:,2]<z[:,0]).all())
    return z


def fit(z,y):
    check(len(z)==len(y))
    if len(y)==0:
        return np.array([12.,2.,-3.])
    w = np.linalg.lstsq(z,np.abs(y),rcond=None)[0]
    return w if sum(y)>=0 else -w


def predict(z,w,sign):
    s = sign
    return s*np.floor(np.maximum(0,s*(z@w))+.5+1e-9).astype(np.int64)


def score(pred,truth):
    ae = np.abs(pred-truth)
    return [int((ae<=1).sum()),int((ae==0).sum()),int(ae.sum())]


def deploy(raw,words,y,goals):
    w = fit(features(raw,words),y)
    return w.tolist(),predict(features(raw,goals),w,1 if sum(y)>=0 else -1)
