"""Compile a bounded streaming expression interpreter from a dictionary."""
from collections import defaultdict
import numpy as np
from bookflow.compile import Emitter
from .graph import Program,check
from .integer_batch import run

STYLE = ('immediate','priority','pending')


def operations():
    a,b = np.indices((7,7))
    return np.stack((np.minimum(a,b),np.maximum(a,b),np.minimum(6,a+b),np.maximum(0,a-b),
                     np.abs(a-b),(a+b)//2,6-np.abs(a-b),b))


TABLE = operations()
# 7 denotes a missing weaker operator, which returns its right argument.
PAIRS = TABLE.reshape(-1).tolist()


def validate(model):
    check(type(model) is list and len(model)==2 and model[0] in STYLE)
    keys = model[1]
    check(type(keys) is list and len(keys)==21 and all(type(i) is int and 0<=i<21 for i in keys))


def build(model):
    validate(model)
    style,keys = model
    e = Emitter()
    token = e.node('input')
    value = e.gather(token,[x%7 for x in range(154)])
    op = e.gather(token,[7]*7+[code%7 for code in keys for _ in range(7)])
    def apply(f,a,b):
        address = e.add(e.node('affine',f,49,0),e.add(e.node('affine',a,7,0),b))
        return e.gather(address,PAIRS)
    high = e.cell()
    tight = apply(op,e.read(high),value)
    if style=='immediate':
        e.write(high,tight)
        return e.finish(tight)
    level = e.gather(token,[2]*7+[code//7 for code in keys for _ in range(7)])
    low,mid = (e.eq(level,e.literal(j)) for j in (0,1))
    middle,waiting = e.cell(),e.cell(7)
    h = e.choose(e.eq(level,e.literal(2)),tight,value)
    prior = apply(e.read(waiting),e.read(middle),e.read(high))
    m = e.choose(mid,prior,e.read(middle))
    w = e.choose(low,e.literal(7),e.choose(mid,op,e.read(waiting)))
    e.write(high,h)
    e.write(middle,m)
    e.write(waiting,w)
    current = apply(w,m,h)
    if style=='priority':
        left,weak = e.cell(),e.cell(7)
        prefix = apply(e.read(weak),e.read(left),prior)
        a = e.choose(low,prefix,e.read(left))
        f = e.choose(low,op,e.read(weak))
        e.write(left,a)
        e.write(weak,f)
        return e.finish(apply(f,a,current))
    # F maps a still-unknown low-level right operand to the overall score.
    # At a low-level operator, replace F by v -> F(op(prior,v)).
    function = e.bank(range(7))
    after = []
    for j,cell in enumerate(function):
        address = apply(op,prior,e.literal(j))
        v = e.choose(low,e.load(function,address),e.read(cell))
        e.write(cell,v)
        after.append(v)
    out = after[0]
    for j,v in enumerate(after[1:],1):
        out = e.choose(e.eq(current,e.literal(j)),v,out)
    return e.finish(out)


def results(raw,queries):
    vm = Program.load(raw)
    groups = defaultdict(list)
    for i,word in enumerate(queries):
        check(type(word) is list and 1<=len(word)<=13)
        check(type(word[0]) is int and 0<=word[0]<7 and all(type(t) is int and 7<=t<154 for t in word[1:]))
        groups[len(word)].append(i)
    z = np.empty(len(queries),dtype=np.int64)
    for group in groups.values():
        z[group] = run(vm,[queries[i] for i in group])[:,-1]
    return z


def orientation(z,y):
    y = np.asarray(y)
    check(z.shape==y.shape and z.ndim==1)
    losses = [int(np.abs(z-y).sum()),int(np.abs(6-z-y).sum())]
    return losses[1]<losses[0],losses


def apply_head(z,reverse):
    check(type(reverse) is bool)
    return 6-z if reverse else z
