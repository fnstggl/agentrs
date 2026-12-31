"""Separate paid commissioning trials on new physical channels."""
from random import Random
import sys
from lab.graph import Program
from lab.telemetry import build
from . import host
from .interface import history, OPEN, prices
from .review.filter_policy import probes
from .records import measure, require, archive, read, canonical, digest

FIRST = 361500


def dissect(raw):
    """Address pairs only. Require the actual producer grammar and canonical order."""
    p = Program.load(raw)
    root = p.ops[p.out]
    require(root[0]=='gather','output')
    i = root[1]
    data = []
    while p.ops[i][0]=='combine':
        _,i,term = p.ops[i]
        _,cond,b,_ = p.ops[term]
        a = p.ops[cond][1]
        left,right = (p.ops[p.ops[p.ops[v][1]][2]][1]-1 for v in (a,b))
        require(0<=left<right<16,'slot pair')
        data.append(16*left+right)
    wire = bytes(reversed(data))
    require(any(raw==build(m,unpack(wire)).dump() for m in (False,True)),'alien program')
    return wire


def unpack(wire):
    require(type(wire) is bytes and len(wire) in (1,16),'length')
    require(all((v>>4)<(v&15) for v in wire),'binding')
    edges = [(1<<(v>>4))|(1<<(v&15)) for v in wire]
    require(sorted(set(edges))==edges,'canonical')
    return edges


def pack_edges(edges):
    return bytes(16*((m&-m).bit_length()-1)+m.bit_length()-1 for m in sorted(edges))


def suggested(packet):
    graph = unpack(packet)
    if len(graph)==16:
        return probes(graph)
    v = graph[0]
    b = v&-v
    return [*map(list,OPEN),*[[v,0]*4 for _ in range(3)],[b,v^b]*4]


def new_device(g,k):
    m,edges,f,miss,flip = host.world(g-1000,k)
    m = not m if k in host.CASES[-2:] else False
    cycle = {2:5,5:10,10:2}
    r = Random(g+300000)
    public = r.sample(range(16),16)
    zero = r.randrange(1,65536)

    def bind(frame):
        return sum(1<<b for j,b in enumerate(public) if frame>>j&1)
    env = m,[bind(v) for v in edges],cycle[f],cycle[miss],1-flip
    def physical(w):
        return [zero^bind(v) for v in w]
    # Translate the reference origin in physical coordinates, preserving
    # the installed assignments in physical wire order throughout.
    def display(physical_frames):
        return host.rates(env,[v^zero for v in physical_frames])
    return physical,display


def goals(g,k):
    def run():
        encode,rate = new_device(g,k)
        x = host.goals(g)
        return x,[rate(encode(w)) for w in x]
    (x,p),cost = measure(run)
    return dict(g=g,k=k,x=x,p=p,cost=cost)


def buy(g,k,donor,mode):
    raw = donor['arms']['peak']['raw']
    packet,tx = measure(dissect,raw)
    physical,display = new_device(g,k)
    noise = Random(g+100000)
    x,y,lines,log = [],[],[],[]
    def run():
        offer = suggested(packet) if mode=='offer' else None
        for n in range(6):
            if n<2:
                w = list(OPEN[n])
            elif offer:
                w = offer[n]
            else:
                from .rival import buy_report
                w,work = buy_report(x,y)
                log.append(dict(before=digest(canonical([x,y,w,work])),work=work))
            line = physical(w)
            bits = [int(noise.random()<p/100) for p in display(line)]
            x.append(w)
            y.append(bits)
            lines.append(line)
    _,cost = measure(run)
    history(x,y,6)
    return dict(g=g,k=k,x=x,y=y,physical=lines,prices=prices(6),cost=cost,log=log,
                sha=digest(canonical([x,y])),tx=tx,packet=packet.hex(),artifact=digest(raw.encode()))


if __name__=='__main__':
    stage = sys.argv[1]
    if stage=='goals':
        archive('receiver-goals',goals,first=FIRST)
    else:
        require(stage in ('active','offer'),'receiver')
        donors = read('refine-rival')
        archive('receive-'+stage,lambda g,k:buy(g,k,donors[g-1000,k],stage),first=FIRST)
