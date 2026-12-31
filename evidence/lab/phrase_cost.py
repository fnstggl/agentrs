"""Conventional prefix pricing in D01 using three delayed totals and two local predicates."""
import numpy as np
from bookflow.compile import Emitter
from phrases.port import model,word
from .graph import check,Program
from .integer_batch import run


def build(kind,matrix=None,glyph=None):
    model(kind,matrix,glyph)
    e = Emitter()
    token = e.node('input')
    if kind=='line':
        return e.finish(e.literal(4))
    if kind=='key':
        return e.finish(e.choose(e.eq(token,e.literal(glyph)),e.literal(3),e.literal(4)))
    table = [0]*25+[b for row in matrix for b in [0]+row]
    prev = e.cell()
    old = e.read(prev)
    e.write(prev,token)
    def allowed(x,y):
        return e.gather(e.add(e.node('affine',x,25,0),y),table)
    pair = allowed(old,token)
    left = e.cell()
    e.write(left,pair)
    triple = e.eq(e.add(e.read(left),allowed(token,old)),e.literal(2))
    previous = e.bank([0,0,0])
    h = list(map(e.read,previous))
    def minus(i,j,bias=0):
        return e.add(i,e.node('affine',j,-1,bias))
    def consider(ok,a,b):
        if kind=='optimal':
            delta = e.gather(minus(a,b,192),[min(0,i-192) for i in range(385)])
            a = e.add(b,delta)
        return e.choose(ok,a,b)
    best = consider(e.eq(pair,e.literal(1)),e.add(h[1],e.literal(5)),e.add(h[0],e.literal(4)))
    final = consider(triple,e.add(h[2],e.literal(8)),best)
    for dst,value in zip(previous,[final,h[0],h[1]]):
        e.write(dst,value)
    return e.finish(minus(final,h[0]))


def execute(raw,x):
    check(type(x) is list and len(x)>0 and 1<=len(x[0])<=44)
    for w in x:
        word(w,len(x[0]))
    vm = Program.load(raw)
    check(vm.dump()==raw)
    return run(vm,x)


def head(z,y):
    truth = np.asarray(y)
    check(truth.size>0 and z.shape==truth.shape)
    return -1 if (z==truth).sum() < (-z==truth).sum() else 1
