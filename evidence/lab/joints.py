"""D01 deployment of a conjunction of learned local feasibility predicates."""
import numpy as np
from bookflow.compile import Emitter
from joints.interface import validate
from .graph import Program, check
from .integer_batch import run

# Rows of (probability of one given z=0, probability given z=1).
LEVELS = np.array([(f,20-m) if s==0 else (20-f,m)
                   for s in range(2) for f in (1,3,5) for m in (1,3,5)], float)/20


def build(shift, masks, edit='intact'):
    """Track viability of settings, never the answer to a whole assembly."""
    check(type(shift) is bool and type(masks) is list and len(masks)==5)
    check(all(type(k) is int and 0<=k<16 for k in masks))
    check(edit in ('intact','cut','sham'))
    e = Emitter()
    token = e.node('input')
    # A clamp constrains x only. Joint two-argument addressing can be cut.
    a, b, offset = [], [], []
    for t in range(89):
        if t < 8:
            i, flag = divmod(t,2)
            if shift and i and flag:
                i = 1 + i%3
            j, which = i, flag
        elif t < 88:
            k, p = divmod(t-8,16)
            i,j = divmod(p,4)
            which = k+2
        else:
            i = j = 0
            which = 7
        a.append(i)
        b.append(i if edit=='cut' else (3-j if edit=='sham' else j))
        offset.append(4*which)
    table = [(mask>>k)&1 for mask in (3,12,*masks,15) for k in range(4)]
    origin = e.gather(token,offset)
    left = e.gather(token,a)
    # Keep both address paths materialized, including under a cut.
    # Emitter shares identical gather nodes. Give the second path its own
    # address coding using an extra unused entry on every arm.
    right = e.gather(token, b+[0])
    one = e.literal(1)
    count = e.literal(0)
    for s in range(16):
        cell = e.cell(1)
        old = e.read(cell)
        bits = [(s>>i)&1 for i in range(4)]
        x = e.gather(left, [2*v for v in bits])
        y = e.gather(right, bits[::-1] if edit=='sham' else bits)
        index = e.add(origin,e.add(x,y))
        e.write(cell,e.choose(e.eq(old,one),e.gather(index,table),old))
        count = e.add(count,old)
    return e.finish(e.gather(count,[0]+[1]*16))


def execute(raw, words):
    program = Program.load(raw)
    check(program.dump()==raw and len(words)>0)
    sizes = list(map(len,words))
    data = np.full((len(words),max(sizes)+1),88,np.int64)
    for i,w in enumerate(words):
        validate(w,10)
        data[i,:len(w)] = w
    z = run(program,data)[np.arange(len(words)),sizes]
    check(np.all((z==0)|(z==1)))
    return z


def fit(z, y):
    """Fit the two-bin head anew, integrating over all 18 calibrations."""
    check(len(z)==len(y) and all(type(v) is int and v in (0,1) for v in y))
    z = np.asarray(z, dtype=np.int64)
    check(z.ndim==1 and np.all((z==0)|(z==1)))
    p = LEVELS[:,z]
    weight = np.where(y,p,1-p).prod(axis=1)
    return (weight@LEVELS)/weight.sum()
