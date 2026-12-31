"""Lower a comparison and occupancy update to ordinary integer D01 code."""
from bookflow.compile import Emitter
from . import port
from .records import digest


def emit(s):
    port.valid(s)
    m,b,g=s
    a=port.assignment(g)
    e=Emitter()
    x=e.node('input')
    h=e.gather(x,[q%8+1 for q in range(224)])
    cell=e.cell()
    used=e.read(cell)
    zero=e.literal(0)
    size=e.add(used,h)
    if m:
        tag=e.gather(x,[a[q//8]if g else q//8 for q in range(224)])
        four=e.literal(4)
        if m==1:
            gap=e.choose(e.eq(tag,e.literal(b)),four,zero)
        else:
            memory=e.cell()
            last=e.read(memory)
            gap=e.choose(e.eq(tag,last),zero,four)
        empty=e.eq(used,zero)
        size=e.add(size,e.choose(empty,zero,gap))
    wrap=e.gather(size,[int(i>12)for i in range(25)])
    new=e.eq(wrap,e.literal(1))
    e.write(cell,e.choose(new,h,size))
    if m>=2:
        saved=tag if m==2 else e.choose(empty,tag,e.choose(new,tag,last))
        e.write(memory,saved)
    z=e.finish(wrap)
    raw=z.dump()
    return dict(s=s,raw=raw,sha=digest(raw.encode()),bytes=len(raw),cells=len(z.initial),
                nodes=len(z.ops),charge=len(z.ops)+sum(len(r[2])for r in z.ops if r[0]=='gather'))
