"""Build a comparison tree and, when requested, a delayed pointer on D01."""
from bookflow.compile import Emitter
from .port import valid
from .records import digest


def emit(s):
    valid(s)
    b,credit,handles=s
    e=Emitter()
    q=e.node('input')
    x=e.gather(q,[v%16 for v in range(256)])
    if b:
        out=e.gather(x,[int(i>=b)for i in range(16)])
    else:
        y=e.gather(q,[v//16 for v in range(256)])
        if credit:
            cell=e.cell()
            last=e.read(cell)
        for i,(p,_) in enumerate(handles):
            tag=e.literal(i)
            dx=e.gather(x,[(j-p%16)**2 for j in range(16)])
            dy=e.gather(y,[(j-p//16)**2 for j in range(16)])
            cost=e.add(dx,dy)
            if credit:
                rebate=e.choose(e.eq(last,tag),e.literal(-credit),e.literal(0))
                cost=e.add(cost,rebate)
            if not i:
                best,who=cost,tag
            else:
                gap=e.add(cost,e.node('affine',best,-1,466))
                closer=e.eq(e.gather(gap,[int(t<466)for t in range(933)]),e.literal(1))
                who=e.choose(closer,tag,who)
                if i+1<len(handles):
                    best=e.choose(closer,cost,best)
        if credit:
            e.write(cell,who)
        out=e.gather(who,[v for _,v in handles])
    z=e.finish(out)
    raw=z.dump()
    return dict(s=s,raw=raw,sha=digest(raw.encode()),bytes=len(raw),cells=len(z.initial),
                nodes=len(z.ops),charge=len(z.ops)+sum(len(u[2])for u in z.ops if u[0]=='gather'))
