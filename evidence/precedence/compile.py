"""Build finite D01 row updates from ordinary bit operations and delayed stores."""
from bookflow.compile import Emitter
from .records import digest
from .port import PAIRS,spec_ok

FLAG=tuple(x>>j&1 for j in range(6) for x in range(64))
ADD=tuple(x|1<<j for j in range(6) for x in range(64))
DROP=tuple(x&~(1<<j) for j in range(6) for x in range(64))
UNION=tuple(x|y for y in range(64) for x in range(64))


def emit(spec):
    m,p=spec
    direct=m in (4,5)
    if direct:
        m-=2
    spec_ok([m,p])
    c=Emitter()
    x=c.node('input')
    z,one=c.literal(0),c.literal(1)
    if m<2:
        lag=c.bank([30]*(1+m))
        v=x
        for cell in lag:
            c.write(cell,v)
            v=c.read(cell)
        out=c.choose(c.eq(x,v),one,z)
    else:
        cells=c.bank([0]*6)
        old=[c.read(i) for i in cells]
        a=c.gather(x,[PAIRS[j][0] for j in p])
        b=c.gather(x,[PAIRS[j][1] for j in p])
        prefix=c.node('affine',a,64,0)
        rhs=c.load(cells,b)
        out=c.gather(c.add(prefix,rhs),FLAG)
        conflict=c.eq(out,one)
        extend=tuple(1<<(i//64) for i in range(384)) if direct else ADD
        with_b=c.gather(c.add(c.node('affine',b,64,0),rhs),extend)
        offset=c.node('affine',with_b,64,0)
        cleared=c.gather(c.add(prefix,with_b),DROP)
        for i,cell in enumerate(cells):
            col=c.add(prefix,old[i])
            has=c.gather(col,(0,)*384 if direct else FLAG)
            source=c.eq(a,c.literal(i))
            include=c.eq(c.choose(source,one,has),one)
            newer=c.choose(include,c.gather(c.add(offset,old[i]),UNION),old[i])
            if m==3:
                revised=c.choose(source,newer if direct else cleared,c.gather(col,DROP))
            else:
                revised=old[i]
            c.write(cell,c.choose(conflict,revised,newer))
    vm=c.finish(out)
    raw=vm.dump()
    return dict(spec=spec,sha=digest(raw.encode()),raw=raw,bytes=len(raw),
                charge=len(vm.ops)+sum(len(v[2]) for v in vm.ops if v[0]=='gather'),
                nodes=len(vm.ops),cells=len(vm.initial))
