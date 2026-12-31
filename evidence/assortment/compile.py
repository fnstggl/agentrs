"""Lower preferences and conditional reuse to D01. No table of answers or rankings."""
from bookflow.compile import Emitter
from .port import valid
from .records import digest

POWERS=tuple(7**j for j in range(8))
PRESENT=tuple(mask>>j&1 for j in range(9) for mask in range(256))


def emit(s):
    valid(s)
    use_last,ranks=s
    e=Emitter()
    x=e.node('input')
    on=e.literal(1)
    available=[e.eq(e.gather(x,PRESENT[256*i:256*(i+1)]),on) for i in range(8)]
    tally=e.literal(0)
    for rank in ranks:
        cur=e.literal(rank[-1])
        for j in reversed(rank[:-1]):
            cur=e.choose(available[j],e.literal(j),cur)
        if use_last:
            cell=e.cell(8)
            prev=e.read(cell)
            addr=e.add(x,e.node('affine',prev,256,0))
            cur=e.choose(e.eq(e.gather(addr,PRESENT),on),prev,cur)
            e.write(cell,cur)
        tally=e.add(tally,e.gather(cur,POWERS))
    vm=e.finish(tally)
    raw=vm.dump()
    return dict(raw=raw,sha=digest(raw.encode()),spec=s,nodes=len(vm.ops),
                cells=len(vm.initial),bytes=len(raw),charge=len(vm.ops)
                +sum(len(v[2])for v in vm.ops if v[0]=='gather'))
