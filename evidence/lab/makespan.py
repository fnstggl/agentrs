"""Compile a reservation program from arithmetic, selectors and delayed writes."""
import numpy as np
from bookflow.compile import Emitter
from .graph import Program,check
from .integer_batch import run
from makespan.interface import validate


def build(kind,pairs,bit):
    check(kind in ('Serial','Invert','Lane','Coupled','Handoff') and
          type(pairs) is list and len(pairs)==24 and
          all(type(t) is list and len(t)==2 and t[0]!=t[1] and
              all(type(j) is int and 0<=j<8 for j in t) for t in pairs) and
          type(bit) is int and 0<=bit<5)
    e = Emitter()
    raw = e.node('input')
    d = e.gather(raw,[1+t%8 for t in range(192)]+[0])
    j = e.gather(raw,[t//8 for t in range(192)]+[0])

    def later(a,b):
        shifted = e.add(a,e.node('affine',b,-1,320))
        flag = e.eq(e.gather(shifted,[0]*320+[1]*321),e.literal(1))
        return e.choose(flag,a,b)

    if kind in ('Handoff','Coupled'):
        machines = e.bank([0]*8)
        i,k = (e.gather(j,list(t)) for t in zip(*pairs))
        u,v = e.load(machines,i),e.load(machines,k)
        if kind=='Handoff':
            stop = e.add(u,d)
            done = e.add(later(stop,v),d)
        else:
            done = stop = e.add(later(u,v),e.add(d,d))
        for idx,cell in enumerate(machines):
            tag = e.literal(idx)
            value = e.choose(e.eq(i,tag),stop,e.choose(e.eq(k,tag),done,e.read(cell)))
            e.write(cell,value)
    elif kind=='Lane':
        machines = e.bank([0,0])
        lane = e.gather(j,[(u>>bit)&1 for u in range(24)])
        done = e.add(e.load(machines,lane),e.add(d,d))
        e.store(machines,lane,done)
    else:
        front = e.cell()
        done = e.read(front)
        e.write(front,e.add(done,e.add(d,d)))
        return e.finish(done)
    top = e.cell()
    out = e.read(top)
    e.write(top,later(out,done))
    p = e.finish(out)
    check(len(p.initial)<=24 and len(p.ops)<=240)
    return p


def execute(raw,words):
    p = Program.load(raw)
    check(p.dump()==raw and len(p.initial)<=24 and len(p.ops)<=240)
    lengths = list(map(len,words))
    data = np.full((len(words),max(lengths)+1),192,dtype=np.int64)
    for j,w in enumerate(words):
        validate(w,20)
        data[j,:len(w)] = w
    a = run(p,data)[np.arange(len(words)),lengths]
    check(a.min()>=0 and a.max()<=320)
    return a


def refit(x,y):
    a,b = np.asarray(x,float),np.asarray(y,float)
    check(a.shape==b.shape==(len(x),) and len(x)>0 and a[0]==0 and np.isfinite(b).all())
    d = a-a.mean()
    slope = (d@(b-b.mean())+(1 if b[0]>=0 else -1))/(d@d+1)
    return np.array([b.mean()-slope*a.mean(),slope])
