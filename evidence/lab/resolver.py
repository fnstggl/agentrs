"""Ordinary D01 comparison, selection and two delayed integer writes per vote."""
import numpy as np
from bookflow.compile import Emitter
from .graph import Program,check
from .integer_batch import run
from resolver.interface import validate


def build(rules):
    check(type(rules) is list and len(rules)==6)
    e = Emitter()
    t = e.node('input')
    fmt = e.gather(t,[j//2 for j in range(21)])
    flag = e.gather(t,[j%2 for j in range(21)])
    out = e.literal(0)
    for k,v in rules:
        check(k in ('Plain','Choose','Revise') and type(v) is list and
              all(type(j) is int and 0<=j<10 for j in v) and sorted(set(v))==v)
        if k=='Plain':
            check(v==[])
            v = list(range(10))
        member = e.gather(fmt,[int(j in v) for j in range(11)])
        key,bit = e.cell(-1),e.cell()
        addr,old = e.read(key),e.read(bit)
        empty = e.eq(addr,e.literal(-1))
        eligible = e.eq(member,e.literal(1))
        e.write(key,e.choose(empty,e.choose(eligible,fmt,addr),addr))
        later = e.choose(e.eq(addr,fmt),flag,old) if k=='Revise' else old
        e.write(bit,e.choose(empty,e.choose(eligible,flag,old),later))
        out = e.add(out,old)
    p = e.finish(out)
    check(len(p.initial)<=24 and len(p.ops)<=240)
    return p


def execute(raw,words):
    p = Program.load(raw)
    check(p.dump()==raw and len(p.initial)<=24 and len(p.ops)<=240)
    lengths = list(map(len,words))
    data = np.full((len(words),max(lengths)+1),20,dtype=np.int64)
    for j,w in enumerate(words):
        validate(w,18)
        data[j,:len(w)] = w
    a = run(p,data)[np.arange(len(words)),lengths]
    check(a.min()>=0 and a.max()<=6)
    return a


def refit(x,y):
    check(len(x)==len(y) and x[0]==[] and y[0] in (0,1))
    return int(y[0])
