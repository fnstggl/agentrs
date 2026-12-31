"""One executable predicate and its delayed stores, with no table of pair answers."""
from .port import valid
from bookflow.compile import Emitter
from council.records import digest


def emit(spec):
    valid(spec)
    m,p=spec
    c=Emitter()
    key=c.node('input')
    z,one=c.literal(0),c.literal(1)
    if m<2:
        prev=key
        for slot in c.bank([64]*(m+1)):
            c.write(slot,prev)
            prev=c.read(slot)
        out=c.choose(c.eq(key,prev),one,z)
    else:
        ready=c.cell()
        anchor=c.bank([0]*6)
        now=[c.gather(key,[v>>i&1 for v in p]) for i in range(6)]
        gap=z
        for cell,v in zip(anchor,now,strict=True):
            gap=c.add(gap,c.choose(c.eq(c.read(cell),v),z,one))
        near=c.gather(gap,[1,1,1,0,0,0,0])
        out=c.choose(c.eq(c.read(ready),one),near,z)
        c.write(ready,one)
        hit=c.eq(out,one)
        for cell,v in zip(anchor,now,strict=True):
            old=c.read(cell)
            if m==3:
                prev=c.cell()
                c.write(prev,v)
                kept=c.choose(c.eq(c.read(prev),v),v,old)
            else:
                kept=old
            c.write(cell,c.choose(hit,kept,v))
    vm=c.finish(out)
    raw=vm.dump()
    return dict(spec=spec,sha=digest(raw.encode()),raw=raw,bytes=len(raw),nodes=len(vm.ops),
                charge=len(vm.ops)+sum(len(v[2]) for v in vm.ops if v[0]=='gather'),cells=len(vm.initial))
