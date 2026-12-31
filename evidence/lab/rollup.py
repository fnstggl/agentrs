"""Translate a temporal expression into D01 arithmetic and delayed writes."""
import numpy as np
from bookflow.compile import Emitter
from lab.graph import Program, check
from lab.integer_batch import run

BINARY = ('add','sub','min','max')
UNARY = ('lag','delta','sum3','min3','max3')
BOUND = 3*7*3**2
POS = tuple(max(i,0) for i in range(-2*BOUND,2*BOUND+1))


def validate(tree):
    """Return leaf and window counts. Reject host values outside the public grammar."""
    todo = [tree]
    leaves = windows = binary = 0
    while todo:
        node = todo.pop()
        if type(node) is int:
            check(0 <= node < 6)
            leaves += 1
        else:
            check(type(node) is list and len(node) in (2,3) and type(node[0]) is str)
            if len(node)==3:
                check(node[0] in BINARY)
                binary += 1
            else:
                check(node[0] in UNARY)
                windows += 1
            todo.extend(node[1:])
        check(leaves <= 7 and windows <= 2 and binary < 7)
    return leaves, windows


def inputs(x):
    z = np.asarray(x)
    check(z.ndim == 3 and z.dtype.kind == 'i' and len(z)>0 and 1<=z.shape[1]<=13 and z.shape[2]==6)
    check(z.min()>=-3 and z.max()<=3)
    pairs = (z.astype(np.int64).reshape(len(z),-1,3)+3)@np.array([1,7,49])
    return pairs


def build(tree):
    _, windows = validate(tree)
    e = Emitter()
    phase, end = e.clock(2)
    word = e.node('input')
    first = e.latch(e.eq(phase, e.literal(0)), word)
    updates = []
    if windows:
        tick = e.cell()
        seen = e.read(tick)
        updates.append((tick,e.gather(seen,(1,2,2))))

    def delay(x):
        cell = e.cell()
        updates.append((cell,x))
        return e.read(cell)

    def neg(x):
        return e.node('affine',x,-1,0)

    def binary(op,x,y):
        if op == 'add':
            return e.add(x,y)
        if op == 'sub':
            return e.add(x,neg(y))
        offset = e.add(x,e.node('affine',y,-1,2*BOUND))
        pos = e.gather(offset,POS)
        return e.add(y,pos) if op == 'max' else e.add(x,neg(pos))

    def emit(t):
        if type(t) is int:
            digit = 7**(t%3)
            return e.gather((first,word)[t//3], tuple(i//digit%7-3 for i in range(343)))
        op = t[0]
        a = emit(t[1])
        if op in BINARY:
            return binary(op,a,emit(t[2]))
        last = delay(a)
        if op == 'lag':
            return last
        if op == 'delta':
            return binary('sub',a,last)
        older = delay(last)
        if op == 'sum3':
            return e.add(e.add(a,last),older)
        # For extrema a missing item can be replaced by the current observation.
        prev = e.choose(e.eq(seen,e.literal(0)),a,last)
        prev2 = e.choose(e.eq(seen,e.literal(2)),older,a)
        return binary(op[:3],binary(op[:3],a,prev),prev2)

    result = emit(tree)
    for cell, value in updates:
        e.write(cell,e.choose(end,value,e.read(cell)))
    return e.finish(result)


def predict(raw, x):
    vm = Program.load(raw)
    check(vm.dump() == raw)
    return run(vm, inputs(x))[:,1::2]


def orientation(pred, y):
    y = np.asarray(y)
    check(y.shape == pred.shape and y.dtype.kind == 'i')
    err = [int(np.abs(y-s*pred).sum()) for s in (1,-1)]
    return (1 if err[0] <= err[1] else -1),err


def refit(raw,x,y):
    return orientation(predict(raw,x),y)


def trace(tree, x):
    """Fast proposal evaluation, separate from the deployment executor."""
    if type(tree) is int:
        return x[:,:,tree]
    op = tree[0]
    a = trace(tree[1],x)
    if op in BINARY:
        b = trace(tree[2],x)
        return (np.add,np.subtract,np.minimum,np.maximum)[BINARY.index(op)](a,b)
    b = np.zeros_like(a)
    b[:,1:] = a[:,:-1]
    if op == 'lag':
        return b
    if op == 'delta':
        return a-b
    c = np.zeros_like(a)
    c[:,2:] = a[:,:-2]
    if op == 'sum3':
        return a+b+c
    b[:,0] = a[:,0]
    c[:,:2] = a[:,:2]
    f = np.minimum if op == 'min3' else np.maximum
    return f(f(a,b),c)
