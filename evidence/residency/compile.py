"""Three ordinary integer state machines. Each keeps at most four recency slots."""
from lab.graph import check
from bookflow.compile import Emitter
from .records import digest
from .port import SPACE


def emit(spec):
    m,w=spec
    check(type(m) is int and 0<=m<=3 and type(w) is list and len(w)==(0 if m<2 else 20)
          and all(type(j) is int and 4<=j<=8 for j in w))
    c=Emitter()
    x=c.node('input')
    z,o,empty=c.literal(0),c.literal(1),c.literal(20)
    if m<2:
        lag=c.bank([20]*(1+m))
        value=x
        for cell in lag:
            c.write(cell,value)
            value=c.read(cell)
        out=c.choose(c.eq(x,value),c.literal(3),z)
    else:
        out=z
        for cap in SPACE:
            slots=c.bank([20]*4)
            old=[c.read(i) for i in slots]
            hit=z
            moved=[x]
            for i,key in enumerate(old):
                hit=c.choose(c.eq(key,x),o,hit)
                if i<3:
                    moved.append(c.choose(c.eq(hit,o),old[i+1],key) if m==3 else key)
            used=z
            for i,cell in enumerate(slots):
                size=c.gather(moved[i],w+[0])
                used=c.add(used,size)
                fits=c.eq(c.gather(used,[int(j<=cap) for j in range(33)]),o)
                keep=c.choose(fits,moved[i],empty)
                if m==2:
                    keep=c.choose(c.eq(hit,o),old[i],keep)
                c.write(cell,keep)
            out=c.add(out,hit)
    vm=c.finish(out)
    raw=vm.dump()
    return dict(spec=spec,sha=digest(raw.encode()),raw=raw,bytes=len(raw),
                charge=len(vm.ops)+sum(len(v[2]) for v in vm.ops if v[0]=='gather'),
                nodes=len(vm.ops),cells=len(vm.initial))
