"""A single D01 graph writes three counters. Decompose only the final integer."""
import numpy as np
from bookflow.compile import Emitter
from .graph import Program,check
from .integer_batch import run

STATIC = ('Original','Recode','Rebind')
MEMORY = ('Immediate','Confirm')


def build(kind,recipe):
    check(kind in STATIC+MEMORY and isinstance(recipe,list))
    if kind in STATIC:
        check(len(recipe)==10 and all(type(v) is int and v in (0,1,2) for v in recipe))
    else:
        check(len(recipe)==3 and all(len(row)==10 for row in recipe))
        check(all(type(v) is int and v in (-1,0,1) for row in recipe for v in row))
    e = Emitter()
    token = e.node('input')
    zero,one = e.literal(0),e.literal(1)
    count = e.bank([0]*3)
    packed = zero
    for j,cell in enumerate(count):
        before = e.read(cell)
        if kind in STATIC:
            advance = e.gather(token,[int(v==j) for v in recipe]+[0])
        else:
            demand = e.gather(token,recipe[j]+[-1])
            lever = e.cell()
            setting = e.read(lever)
            different = e.choose(e.eq(setting,demand),zero,one)
            step = e.choose(e.eq(demand,e.literal(-1)),zero,different)
            if kind=='Confirm':
                pending = e.cell()
                # The switch has only two values, so each new request for the
                # other value matches a pending one as long as it persists.
                advance = e.choose(e.eq(e.read(pending),one),step,zero)
                e.write(pending,e.choose(e.eq(advance,one),zero,step))
            else:
                advance = step
            e.write(lever,e.choose(e.eq(advance,one),demand,setting))
        e.write(cell,e.add(before,advance))
        digit = before if j==0 else e.node('affine',before,64**j,0)
        packed = e.add(packed,digit)
    return e.finish(packed)


def decode(packed):
    z = np.asarray(packed)
    check(z.ndim==1 and z.dtype.kind in 'iu' and z.min()>=0 and z.max()<64**3)
    data = np.column_stack([z//(64**j)%64 for j in range(3)])
    check(data.max()<=40)
    return data


def execute(raw,jobs):
    p = Program.load(raw)
    check(p.dump()==raw and len(jobs)>0)
    check(all(type(w) is list and len(w)<=40 and all(type(j) is int and 0<=j<10 for j in w)
              for w in jobs))
    n = max(map(len,jobs))
    x = np.full((len(jobs),n+1),10,dtype=np.int64)
    for i,w in enumerate(jobs):
        x[i,:len(w)] = w
    z = run(p,x)[np.arange(len(x)),np.array(list(map(len,jobs)))]
    return decode(z)


def refit(v,y):
    a,b = np.asarray(v,float),np.asarray(y,float)
    check(a.shape==(len(y),3) and b.shape==(len(y),) and np.isfinite(b).all() and
          len(y)>0 and (a[0]==0).all() and ((a>=0)&(a<=40)).all())
    design = np.column_stack([np.ones(len(y)),a])
    gram = design.T@design+np.diag([0.,.1,.1,.1])
    rhs = design.T@b
    rhs[1:] += .35*(1 if b[0]>=0 else -1)
    return np.linalg.solve(gram,rhs)


def predict(v,head):
    return np.asarray(v)@head[1:]+head[0]
