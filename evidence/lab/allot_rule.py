"""Typed additive updates for an ordered two-list comparison, using D01 only."""
from itertools import product
from functools import lru_cache
import numpy as np
from bookflow.compile import Emitter
from .graph import check
from .allot import table


def truth(rule):
    a,b,c,d,t = rule
    return tuple(int(a*i+b*j+c*k+d*h>=t) for i,j,k,h in product((0,1),repeat=4))


@lru_cache(1)
def grammar():
    choices = {}
    for w in product(range(4),repeat=4):
        for t in range(1,sum(w)+1) if sum(w) else (0,1):
            rule = (*w,t)
            key = truth(rule)
            order = (sum(z>0 for z in w),sum(w),t,w)
            if key not in choices or order<choices[key][0]:
                choices[key] = (order,rule)
    return tuple(sorted(r[1] for r in choices.values()))


def emit(rule,v,edit='none'):
    check(edit in ('none','cut','sham'))
    check(len(rule)==5 and all(type(j) is int for j in rule) and tuple(rule) in grammar())
    check(type(v) is list and len(v)==2 and all(type(row) is list and len(row)==8 and
          all(type(t) is int and -64<=t<=64 for t in row) for row in v))
    e = Emitter()
    zero,one = e.literal(0),e.literal(1)
    raw = e.node('input')
    tag = e.gather(raw,[1]*256+[2]*256+[0])
    job,slot = e.eq(tag,one),e.eq(tag,e.literal(2))
    if rule[0]:
        demand = e.gather(raw,[-z for z in table(v[0])]+[0]*257)
        offer = e.gather(raw,[0]*256+table(v[1])+[0])
        marker = e.cell()
        size = e.read(marker)
        e.write(marker,e.choose(job,e.add(size,one),size))
    left = diagonal = zero
    for j in range(8):
        state = e.cell()
        up = e.read(state)
        index = e.literal(j)
        inputs = []
        if rule[0]:
            storage = e.cell(-513)
            old = e.read(storage)
            new = e.choose(e.eq(size,index),demand,old)
            e.write(storage,e.choose(job,new,old))
            pos = e.add(e.add(old,offer),e.literal(1025))
            inputs.append(e.gather(pos,[0]*1025+[rule[0]]*1025))
        routed = left
        if rule[2] and edit!='none':
            routed = e.node('affine',diagonal if edit=='cut' else left,1,0)
        for use,src in zip(rule[1:3],(up,routed)):
            if use:
                inputs.append(e.choose(e.eq(src,diagonal),zero,e.literal(use)))
        if rule[3]:
            inputs.append(e.choose(e.eq(diagonal,index),e.literal(rule[3]),zero))
        acc = zero if not inputs else inputs[0]
        for term in inputs[1:]:
            acc = e.add(acc,term)
        step = e.gather(acc,[int(z>=rule[4]) for z in range(sum(rule[:4])+1)])
        left = e.add(diagonal,step)
        e.write(state,e.choose(slot,left,up))
        diagonal = up
    g = e.finish(diagonal)
    check(len(g.initial)<=24)
    return g


def grid(rule,mask):
    # Arbitrary literal arithmetic, including edits outside a valid matching rule.
    m = np.asarray(mask,dtype=np.int16)
    state = np.zeros((*m.shape[:-2],m.shape[-2]+1),np.int16)
    for t in range(m.shape[-1]):
        new = np.zeros_like(state)
        for j in range(m.shape[-2]):
            diag = state[...,j]
            score = (rule[0]*m[...,j,t]+rule[1]*(state[...,j+1]!=diag)+
                     rule[2]*(new[...,j]!=diag)+rule[3]*(diag==j))
            new[...,j+1] = diag+(score>=rule[4])
        state = new
    return state[...,-1]
