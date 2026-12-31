"""D01 implementation of three replicated mark rules on bounded vector clocks."""
from itertools import product
from bookflow.compile import Emitter
from .graph import check

MODES = ('arrival','set','clear')
EVENTS = tuple(product(range(2),range(3),range(4),range(4),range(4)))


def build(mode):
    check(mode in MODES)
    e = Emitter()
    cmd = e.node('input')
    def event(fn):
        return e.gather(cmd,[int(fn(s,a,v)) for s,a,*v in EVENTS])
    if mode=='arrival':
        return e.finish(event(lambda s,a,v:s))
    def reduce_pair(x,y,fn):
        addr = e.add(e.node('affine',x,4,0),y)
        return e.gather(addr,[int(fn(i,j)) for i in range(4) for j in range(4)])
    def peak(fn):
        c = e.cell()
        now = reduce_pair(e.read(c),event(fn),max)
        e.write(c,now)
        return now
    def any_bit(vals):
        return e.gather(e.add(e.add(vals[0],vals[1]),vals[2]),[0,1,1,1])
    if mode=='set':
        adds = [peak(lambda s,a,v:v[j] if s and a==j else 0) for j in range(3)]
        removed = [peak(lambda s,a,v:v[j] if not s else 0) for j in range(3)]
        return e.finish(any_bit([reduce_pair(x,y,lambda i,k:i>k) for x,y in zip(adds,removed)]))
    clears = [peak(lambda s,a,v:v[j] if not s and a==j else 0) for j in range(3)]
    bits = []
    for site in range(3):
        row = [peak(lambda s,a,v:v[j] if s and a==site else 0) for j in range(3)]
        valid = e.gather(row[site],[0,1,1,1])
        for x,y in zip(row,clears):
            valid = e.gather(e.add(valid,reduce_pair(x,y,lambda i,k:i>=k)),[0,0,1])
        bits.append(valid)
    return e.finish(any_bit(bits))


def infer(replies):
    check(len(replies)==3 and all(type(y) is int and y in (0,1) for y in replies))
    reverse = 1-replies[0]
    pair = tuple(y^reverse for y in replies[1:])
    check(pair in ((0,1),(1,1),(0,0)))
    return {(0,1):'arrival',(1,1):'set',(0,0):'clear'}[pair],reverse
