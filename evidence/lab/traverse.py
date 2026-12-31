"""Compile relative observations as delayed D01 programs."""
import numpy as np
from bookflow.compile import Emitter
from survey.port import legal,model,DELTA
from .graph import check,Program
from .integer_batch import run

STEP=[24*((r+dy)%24)+(c+dx)%24 for r in range(24) for c in range(24) for dy,dx in DELTA]


def build(kind,field=None,direction=None):
    model(kind,field,direction)
    e=Emitter()
    token=e.node('input')
    one=e.literal(1)
    if kind=='flat':
        return e.finish(one)
    two=e.literal(2)
    if kind=='key':
        return e.finish(e.choose(e.eq(token,e.literal(direction)),two,one))
    flag=e.cell()
    boot=e.eq(e.read(flag),e.literal(0))
    e.write(flag,one)
    cell=e.cell()
    old=e.read(cell)
    cmd=e.choose(boot,e.literal(4),token)
    address=e.add(e.node('affine',old,5,0),cmd)
    site=e.choose(boot,token,e.gather(address,STEP))
    e.write(cell,site)
    current=e.gather(site,field)
    last=e.cell()
    previous=e.read(last)
    e.write(last,current)
    if kind=='edge':
        ref=previous
    else:
        mem=e.cell()
        value=e.read(mem)
        if kind=='lag':
            ref=value
            pending=previous
        elif kind=='start':
            ref=pending=value
        else:
            direction=e.cell(4)
            ref=e.choose(e.eq(cmd,e.read(direction)),value,previous)
            e.write(direction,cmd)
            pending=ref
        e.write(mem,e.choose(boot,current,pending))
    return e.finish(e.choose(e.eq(ref,current),one,two))


def execute(raw,x):
    check(type(x) is list and len(x)>0)
    n=len(x[0])-1
    check(n in (12,24))
    for w in x:
        legal(w,n)
    graph=Program.load(raw)
    check(graph.dump()==raw)
    return run(graph,x)[:,1:]


def fit(z,y):
    y=np.asarray(y)
    check(z.shape==y.shape and y.size>0)
    return 1 if (z==y).sum()>=(-z==y).sum() else -1
