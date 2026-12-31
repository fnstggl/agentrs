"""Compile a placement, two coordinate accumulators and independently addressed rows."""
from .port import valid
from council.records import digest
from bookflow.compile import Emitter


def emit(spec):
    valid(spec)
    m,p=spec
    c=Emitter()
    x=c.node('input')
    low,high=c.literal(0),c.literal(1)
    if m<2:
        old=x
        for cell in c.bank([48]*(1+m)):
            c.write(cell,old)
            old=c.read(cell)
        flag=c.choose(c.eq(x,old),high,low)
    else:
        axes=c.bank([0,0])
        row,col=[c.gather(c.add(c.read(j),c.gather(x,ds)),[i%7 for i in range(13)])
                 for j,ds in zip(axes,([v//7 for v in p],[v%7 for v in p]),strict=True)]
        c.write(axes[0],row)
        c.write(axes[1],col)
        tile=c.bank([1,0,0,0,0,0,0])
        word=c.load(tile,row)
        bit=c.gather(col,[1<<j for j in range(7)])
        flag=c.gather(c.add(c.node('affine',col,128,0),word),
                      [v>>j&1 for j in range(7) for v in range(128)])
        remove=low if m==2 else c.node('affine',bit,-1,0)
        update=c.add(word,c.choose(c.eq(flag,high),remove,bit))
        c.store(tile,row,update)
    vm=c.finish(flag)
    raw=vm.dump()
    return dict(sha=digest(raw.encode()),raw=raw,spec=spec,bytes=len(raw),nodes=len(vm.ops),
                charge=len(vm.ops)+sum(len(v[2]) for v in vm.ops if v[0]=='gather'),cells=len(vm.initial))
