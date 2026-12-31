"""One bounded D01 program over raw bytes. No pair or sequence response tables."""
import numpy as np
from bookflow.compile import Emitter
from .graph import Program,check
from .integer_batch import run


def table(weights):
    return [sum(w*(2*((j>>i)&1)-1) for i,w in enumerate(weights)) for j in range(256)]


def build(kind,v):
    check(kind in ('Aligned','Reverse','Binding','Queue','Flexible') and
          type(v) is list and len(v)==2 and all(type(w) is list and len(w)==8 and
          all(type(z) is int and -64<=z<=64 for z in w) for w in v))
    e = Emitter()
    raw = e.node('input')
    zero,one = e.literal(0),e.literal(1)
    job = e.eq(e.gather(raw,[1]*256+[0]*257),one)
    slot = e.eq(e.gather(raw,[0]*256+[1]*256+[0]),one)
    minus = e.gather(raw,[-z for z in table(v[0])]+[0]*257)
    plus = e.gather(raw,[0]*256+table(v[1])+[0])
    size = e.cell()
    i = e.read(size)
    e.write(size,e.choose(job,e.add(i,one),i))

    def difference(a,b,shift):
        return e.add(a,e.node('affine',b,-1,shift))

    admissible = []
    for j in range(8):
        dest = e.cell(-513)
        d = e.read(dest)
        value = e.choose(e.eq(i,e.literal(j)),minus,d)
        e.write(dest,e.choose(job,value,d))
        address = e.add(e.add(d,plus),e.literal(1025))
        flag = e.gather(address,[0]*1025+[1]*1025)
        admissible.append(e.eq(flag,one))

    if kind=='Flexible':
        diag = left = zero
        for fits in admissible:
            state = e.cell()
            up = e.read(state)
            bigger = e.gather(difference(left,up,8),[0]*8+[1]*9)
            skip = e.choose(e.eq(bigger,one),left,up)
            here = e.choose(fits,e.add(diag,one),skip)
            e.write(state,e.choose(slot,here,up))
            left,diag = here,up
        out = diag
    else:
        result = e.cell()
        out = e.read(result)
        if kind=='Queue':
            pointer = out
        else:
            index = e.cell()
            pointer = e.read(index)
            e.write(index,e.choose(slot,e.add(pointer,one),pointer))
        yes = zero
        for j,fits in enumerate(admissible):
            yes = e.choose(e.eq(pointer,e.literal(j)),e.choose(fits,one,zero),yes)
        e.write(result,e.choose(slot,e.add(out,yes),out))
    program = e.finish(out)
    check(len(program.initial)<=24)
    return program


def tokens(item):
    check(type(item) is list and len(item)==2 and
          all(type(row) is list and len(row)<=n and
          all(type(t) is int and 0<=t<256 for t in row)
          for row,n in zip(item,(8,12))))
    return item[0]+[j+256 for j in item[1]]+[512]


def execute(raw,items):
    p = Program.load(raw)
    check(p.dump()==raw and len(p.initial)<=24)
    lines = [tokens(row) for row in items]
    data = np.full((len(lines),max(map(len,lines))),512,dtype=np.int64)
    for j,line in enumerate(lines):
        data[j,:len(line)] = line
    values = run(p,data)[np.arange(len(data)),np.array(list(map(len,lines)))-1]
    check(np.min(values)>=0 and np.max(values)<=8)
    return values


def refit(x,y):
    a,b = np.asarray(x,float),np.asarray(y,float)
    check(a.shape==b.shape==(len(x),) and len(x)>0 and a[0]==0 and
          np.isfinite(a).all() and np.isfinite(b).all())
    u,t = a-a.mean(),b-b.mean()
    slope = (u@t+.25*(1 if b[0]>=0 else -1))/(u@u+.1)
    return np.array([b.mean()-slope*a.mean(),slope])
