"""Compile shared field histories to typed state reads and simultaneous writes."""
from collections import defaultdict
import numpy as np
from bookflow.compile import Emitter
from .infix import TABLE,PAIRS
from .graph import Program,check
from .integer_batch import run

FLAT = ['flat',0,[],[]]
NEUTRAL = np.array([6,0,0,6,0,0,0],dtype=np.int16)
# Lookup of the effect of a recalled score after a diagnostic line break.
OBSERVED = TABLE[np.arange(7),NEUTRAL]


def validate(model):
    check(type(model) is list and len(model)==4)
    mode,s,w,r = model
    check(mode in ('flat','last','total') and type(s) is int and 0<=s<7)
    if mode=='flat':
        check(w==r==[])
        return
    check(s==0 and type(w) is type(r) is list and len(w)==len(r)==21)
    check(all(type(j) is int and 0<=j<7 for j in w+r) and len(set(w))==7)
    check(sorted(r)==sorted(list(range(7))*3))


def build(model):
    validate(model)
    mode,shift,writes,reads = model
    e = Emitter()
    t = e.node('input')
    score = e.cell()
    def function(i):
        return (i+shift)%7
    operations = [function(k) for k in range(21)]
    op = e.gather(t,[7]*7+[f for f in operations for _ in range(7)]+operations)
    value = e.gather(t,[i%7 for i in range(154)]+[0]*21)
    operand = value
    if mode!='flat':
        cells = e.bank([0]*7)
        access = e.gather(t,[0]*154+reads)
        write = e.gather(t,[-1]*7+[v for v in writes for _ in range(7)]+[-1]*21)
        is_read = e.eq(e.gather(t,[0]*154+[1]*21),e.literal(1))
        operand = e.choose(is_read,e.load(cells,access),value)
        for j,c in enumerate(cells):
            updated = value
            if mode=='total':
                updated = e.gather(e.add(e.read(c),value),[min(i,6) for i in range(13)])
            e.write(c,e.choose(e.eq(write,e.literal(j)),updated,e.read(c)))
    address = e.add(e.node('affine',op,49,0),e.add(e.node('affine',e.read(score),7,0),operand))
    result = e.gather(address,PAIRS)
    e.write(score,result)
    return e.finish(result)


def results(raw,words):
    vm = Program.load(raw)
    groups = defaultdict(list)
    for i,w in enumerate(words):
        check(type(w) is list and 1<=len(w)<=13 and all(type(x) is int and 0<=x<175 for x in w))
        check(w[0]<7)
        groups[len(w)].append(i)
    z = np.empty(len(words),dtype=np.int64)
    for group in groups.values():
        z[group] = run(vm,[words[j] for j in group])[:,-1]
    return z


def flatten(model):
    validate(model)
    return model[2],model[3],model[0]=='total'


def probe(writes,read):
    check(type(read) is int and 0<=read<21 and 1<=len(writes)<=3)
    check(all(type(k) is type(v) is int and 0<=k<21 and 0<=v<=6 for k,v in writes))
    return [0]+[7*(k+1)+v for k,v in writes]+[int(NEUTRAL[read%7]),154+read]
