"""Compile a translated binary mask and layer updates to D01."""
import numpy as np
from lab.graph import check,Program
from lab.integer_batch import run
from bookflow.compile import Emitter

ONES = tuple(i.bit_count() for i in range(16))
UNION = tuple((i>>4)|(i&15) for i in range(256))
JOINT = tuple((i>>4)&(i&15) for i in range(256))


def masks(tile):
    check(len(tile)==len(set(tile))==17 and all(type(i) is int and 0<=i<64 for i in tile))
    shape = set(tile)
    for h in range(0,64,4):
        yield tuple(sum(1<<i for i in range(4)
                        if ((h//8-t//8)&7)*8+((h+i-t)&7) in shape) for t in range(64))


def build(k,tile=()):
    e = Emitter()
    token = e.node('input')
    if k in ('Keep','Flip','Offset'):
        num = e.cell()
        delta = e.literal(17)
        if k=='Offset':
            prev = e.cell(-1)
            delta = e.choose(e.eq(token,e.read(prev)),e.literal(0),delta)
            e.write(prev,token)
        result = e.add(e.read(num),delta)
        e.write(num,result)
        return e.finish(result)
    check(k in ('Single','Double'))
    total = None
    for table in masks(tile):
        carry = e.gather(token,table)
        for j in range(1+(k=='Double')):
            reg = e.cell()
            address = e.add(e.node('affine',e.read(reg),16,0),carry)
            new = e.gather(address,UNION)
            e.write(reg,new)
            count = e.gather(new,ONES)
            total = count if total is None else e.add(total,count)
            if k=='Double' and not j:
                carry = e.gather(address,JOINT)
    return e.finish(total)


def counts(raw,words,scalar=False):
    vm = Program.load(raw)
    check(vm.dump()==raw)
    if scalar or len(words)<8:
        return np.array([vm.run(w)[-1] for w in words],np.int64)
    size = np.array([len(w) for w in words])
    x = np.zeros((len(size),size.max()),np.int64)
    for i,w in enumerate(words):
        x[i,:len(w)] = w
    return run(vm,x)[np.arange(len(x)),size-1]


def design(m):
    return np.stack([np.ones(len(m)),m],axis=1)


def fit(m,y):
    check(len(m)==len(y))
    if len(y)==0:
        return np.array([6.5,2.])
    return np.linalg.lstsq(design(m),np.abs(y),rcond=None)[0]


def predict(m,coef,sign):
    return sign*np.floor(np.maximum(0,design(m)@coef)+.5+1e-9).astype(int)


def grade(y,q):
    d = np.abs(np.asarray(y)-q)
    return [int((d<=1).sum()),int((d==0).sum()),int(d.sum())]
