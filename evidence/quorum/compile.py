"""Lower the update into ordinary D01 operations with simultaneous writes."""
from bookflow.compile import Emitter
from .port import valid
from .records import digest


def emit(s):
    valid(s)
    mode,rows=s
    e=Emitter()
    x=e.node('input')
    kind=e.gather(x,[v//64 for v in range(129)])
    lo,hi,pulse=[e.eq(kind,e.literal(j)) for j in range(3)]
    done=e.cell()
    e.write(done,e.choose(pulse,e.literal(1),e.literal(0)))
    now=[e.cell() for _ in range(12)]
    old=[e.cell() for _ in now] if mode==3 else now
    out=e.literal(0)
    for i in range(12):
        load=lo if i<6 else hi
        bit=e.gather(x,[(v>>(i%6))&1 for v in range(129)])
        value=e.read(now[i])
        tick=value
        if mode:
            a,b,c=rows[i]
            vote=e.add(e.add(e.read(old[a]),e.read(now[b])),e.read(now[c]))
            tick=e.gather(vote,[0,0,1,1])
            if mode==1:
                tick=e.choose(e.eq(e.read(done),e.literal(1)),value,tick)
        if mode==3:
            e.write(old[i],e.choose(pulse,value,e.choose(load,bit,e.read(old[i]))))
        result=e.choose(pulse,tick,e.choose(load,bit,value))
        e.write(now[i],result)
        out=e.add(out,e.node('affine',result,1<<i,0))
    vm=e.finish(out)
    raw=vm.dump()
    return dict(s=s,raw=raw,sha=digest(raw.encode()),bytes=len(raw),cells=len(vm.initial),
                nodes=len(vm.ops),charge=len(vm.ops)+sum(len(v[2])for v in vm.ops if v[0]=='gather'))
