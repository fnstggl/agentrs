"""D01 comparison of signed site estimates under a spatial threshold."""
import math
import bisect
from functools import lru_cache
from bookflow.compile import Emitter
from .graph import check
from .traverse import STEP
from .waypoint import CODES

LIMITS=(1,2,4,9,16,36,288)
FIXED=[round(900*2/math.pi*math.asin(math.exp(-d/9))) for d in LIMITS]
CHANGE=tuple(2 if v<3844 else 1 for v in range(11289))


def build(code,values,tau,blank=False,cut=False):
    check(type(code) is list and all(type(x) is int for x in code) and tuple(code) in CODES)
    check(type(values) is list and len(values)==576 and all(type(x) is int and -31<=x<=31 for x in values))
    check(type(tau) is list and len(tau)==7 and all(type(x) is int and 0<=x<=900 for x in tau))
    check(type(blank) is type(cut) is bool)
    e=Emitter()
    token=e.node('input')
    first,pos,memory,last=e.bank([0,0,0,4])
    one,two=e.literal(1),e.literal(2)
    boot=e.eq(e.read(first),e.literal(0))
    e.write(first,one)
    cmd=e.choose(boot,e.literal(4),token)
    prev=e.read(pos)
    current=e.choose(boot,token,e.gather(e.add(e.node('affine',prev,5,0),cmd),STEP))
    e.write(pos,current)
    same=e.eq(e.read(last),cmd)
    e.write(last,cmd)
    mem=e.read(memory)
    def operand(ops,a,b):
        return ops[a] if a==b else e.choose(same,ops[b],ops[a])
    reference=operand([prev,mem],*code[:2])
    pending=operand([mem,prev,current],*code[2:])
    e.write(memory,e.choose(boot,current,pending))

    def minus(x,y,offset):
        return e.add(x,e.node('affine',y,-1,offset))
    def axis(table):
        delta=minus(e.gather(current,table),e.gather(reference,table),23)
        return e.gather(delta,[min(abs(i),24-abs(i))**2 for i in range(-23,24)])
    squared=e.add(axis([i//24 for i in range(576)]),axis([i%24 for i in range(576)]))
    table=[4*tau[-1 if cut else bisect.bisect_left(LIMITS,d)] for d in range(289)]
    penalty=e.gather(squared,table)
    def site(where):
        val=e.gather(where,values)
        at=e.add(val,e.literal(31))
        sign=e.gather(at,[int(i>0 or (blank and i==0)) for i in range(-31,32)])
        known=e.gather(at,[int(abs(i)==31) for i in range(-31,32)])
        return val,sign,known
    a,i,u=site(current)
    b,j,v=site(reference)
    fallback=e.choose(e.eq(i,j),one,two)
    squares=[z*z for z in range(-62,63)]
    # Four times the signed product is the difference of the two squares.
    plus=e.gather(e.add(e.add(a,b),e.literal(62)),squares)
    diff=e.gather(minus(a,b,62),squares)
    index=e.add(minus(plus,diff,3844),penalty)
    learned=e.gather(index,CHANGE)
    return e.finish(e.choose(e.eq(e.add(u,v),e.literal(0)),learned,fallback))
