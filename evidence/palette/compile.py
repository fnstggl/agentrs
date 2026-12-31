"""D01 expansion with generic bit extraction and a five-deep stack."""
from bookflow.compile import Emitter
from lab.graph import check
from .records import digest

BITS=tuple((v>>i)&1 for i in range(8) for v in range(256))


def valid(spec):
    mode,p=spec
    check(type(mode) is int and mode in (0,1,2))
    if not mode:
        check(len(p)==1 and type(p[0]) is int and 0<=p[0]<8)
    else:
        check(len(p)==24)
        for row in p:
            check(len(row)==5 and all(type(v) is int for v in row) and
                  len(set(row[:3]))==3 and all(0<=v<8 for v in row[:3]) and
                  row[3] in (0,1) and row[4] in (0,1))


def emit(spec):
    valid(spec)
    m,p=spec
    c=Emitter()
    u=c.node('input')
    if not m:
        out=c.gather(u,[(v>>p[0])&1 for v in range(256)])
    else:
        phase,end=c.clock(2)
        z,one,root=c.literal(0),c.literal(1),c.literal(24)
        command=c.latch(c.eq(phase,z),u)
        change=c.eq(c.gather(command,[int(j<48) for j in range(50)]),one)
        push=c.eq(c.gather(command,[int(24<=j<48) for j in range(50)]),one)
        pop=c.eq(command,c.literal(48))
        key=c.gather(command,[j%24 for j in range(50)])

        def conditional(ref):
            def field(j,scale=1):
                return c.gather(ref,[row[j]*scale for row in p]+[0])
            def bit(j):
                return c.gather(c.add(u,field(j,256)),BITS)
            def invert(value,flip):
                return c.choose(c.eq(value,flip),z,one)
            return c.choose(c.eq(bit(0),one),invert(bit(1),field(3)),invert(bit(2),field(4)))

        value=conditional(key) if m==1 else key
        cells=c.bank([24]*6)
        prior=[c.read(i) for i in cells]+[root]
        for i,k in enumerate(cells):
            step=c.choose(change,value,prior[0]) if not i else c.choose(push,prior[i-1],prior[i])
            nxt=c.choose(pop,prior[i+1],step)
            c.write(k,c.choose(end,nxt,prior[i]))
            if i==0:
                current=nxt
        show=conditional(current) if m==2 else current
        out=c.choose(c.eq(current,root),c.gather(u,[x&1 for x in range(256)]),show)
    vm=c.finish(out)
    raw=vm.dump()
    return dict(raw=raw,sha=digest(raw.encode()),spec=spec,bytes=len(raw),
                nodes=len(vm.ops),cells=len(vm.initial),
                charge=len(vm.ops)+sum(len(node[2]) for node in vm.ops if node[0]=='gather'))
