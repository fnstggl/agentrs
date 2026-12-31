"""Combine two reads, equality and select. No conditional traversal opcode."""
from bookflow.compile import Emitter
from itinerary.compile import DIGIT,emit as simple
from .records import require,digest


def unpack(v):
    a,j=divmod(v,5)
    return a,j+int(j>=a)


def emit(s):
    require(type(s) is list and len(s)==2 and type(s[0]) is int and
            type(s[1]) is list,'form')
    back,words=s
    if len(words)<2:
        return simple(s)
    require(back in (0,1) and len(words)==9 and all(type(v) is int and
            0<=v<30 for v in words),'route')
    steps=[unpack(v)for v in words]
    e=Emitter()
    x=e.node('input')
    phase,end=e.clock(7)
    used=sorted({c for pair in steps for c in pair})
    base={c:e.node('affine',e.latch(e.eq(phase,e.literal(c)),x),4,0)for c in used}
    old=e.cell()
    have=e.cell()
    start=e.choose(end,x,e.literal(0))
    cur=e.choose(e.eq(e.read(have),e.literal(1)),e.read(old),start)
    previous=cur
    for a,b in steps:
        p=e.gather(e.add(base[a],cur),DIGIT)
        q=e.gather(e.add(base[b],cur),DIGIT)
        reject=e.eq(p,previous if back else cur)
        previous,cur=cur,e.choose(reject,q,p)
    e.write(old,e.choose(end,cur,e.read(old)))
    e.write(have,e.choose(end,e.literal(1),e.read(have)))
    vm=e.finish(cur)
    raw=vm.dump()
    return dict(raw=raw,sha=digest(raw.encode()),spec=s,nodes=len(vm.ops),
                cells=len(vm.initial),bytes=len(raw),charge=len(vm.ops)
                +sum(len(v[2])for v in vm.ops if v[0]=='gather'))
