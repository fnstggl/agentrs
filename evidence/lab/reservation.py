"""Compile total reassignment as a delayed partition update with saturation."""
import numpy as np
from bookflow.compile import Emitter
from reserve.port import program,request
from .graph import check,Program
from .integer_batch import run


def build(kind,jobs,edit='intact'):
    program(kind,jobs)
    check(edit in ('intact','propagate','spare','sham'))
    e = Emitter()
    token = e.node('input')
    zero,one = e.literal(0),e.literal(1)
    idle = e.eq(token,zero)
    if kind=='single':
        cells = e.bank([0]*10)
        dest = e.gather(token,[10]+[v[0] for v in jobs])
        free = e.eq(e.load(cells,dest),zero)
        e.store(cells,dest,one)
        return e.finish(e.choose(idle,zero,e.choose(free,one,zero)))
    cells = e.bank(range(10))
    # A value is the component name (0..9) plus 10 if no spare remains.
    first = int(edit=='sham')
    i = e.gather(token,[0]+[v[first] for v in jobs])
    j = e.gather(token,[0]+[v[1-first] for v in jobs])
    a,b = e.load(cells,i),e.load(cells,j)
    same = e.eq(a,b)
    if kind=='reserve':
        valid = e.choose(same,zero,one)
        merged = a
    else:
        full = lambda v:e.gather(v,[0]*10+[1]*10)
        both = e.add(full(a),full(b))
        valid = e.choose(e.eq(both,e.literal(2)),zero,one)
        saturated = e.choose(same,one,e.choose(e.eq(both,zero),zero,one))
        label = e.gather(a,list(range(10))*2)
        extra = e.choose(e.eq(saturated,one),e.literal(10),zero)
        merged = e.add(label,zero if edit=='spare' else extra)
    admitted = e.choose(idle,zero,valid)
    write = e.eq(admitted,one)
    for pos,cell in enumerate(cells):
        old = e.read(cell)
        # The propagation cut updates only the two named endpoints.
        match = e.literal(pos) if edit=='propagate' else old
        left,right = (i,j) if edit=='propagate' else (a,b)
        changed = e.choose(e.eq(match,left),merged,e.choose(e.eq(match,right),merged,old))
        e.write(cell,e.choose(write,changed,old))
    return e.finish(admitted)


def execute(raw,x):
    vm = Program.load(raw)
    check(vm.dump()==raw and len(x)>0)
    length = len(x[0])
    check(length in (14,24))
    for w in x:
        request(w,length)
    z = run(vm,np.asarray(x,np.int64))
    check(np.all((z==0)|(z==1)))
    return z


def fit(z,y):
    z,y = np.asarray(z),np.asarray(y)
    check(z.shape==y.shape and z.ndim==2 and z.dtype.kind==y.dtype.kind=='i')
    check(np.isin(z,[0,1]).all() and np.isin(y,[0,1]).all())
    result = np.arange(2)
    for v in (0,1):
        margin = int((2*y[z==v]-1).sum())
        if margin:
            result[v] = int(margin>0)
    return result
