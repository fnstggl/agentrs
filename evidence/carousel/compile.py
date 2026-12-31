"""Lower simultaneous proposals and contacts to checked D01 primitives."""
from bookflow.compile import Emitter
from .port import valid
from .records import digest

WINDOW=tuple(int((j-p)%13<4) for p in range(13) for j in range(13))


def emit(spec):
    valid(spec)
    mode,rows=spec
    e=Emitter()
    x=e.node('input')
    cmd=e.gather(x,[i%8 for i in range(104)])
    window=e.gather(x,[13*(i//8) for i in range(104)])
    zero=e.literal(0)
    one=e.literal(1)
    sites=[e.cell(2*j) for j in range(6)]
    holds=[e.cell() for j in range(6)] if mode==2 else []
    old=[e.read(i) for i in sites]
    prop=[]
    for j,row in enumerate(rows):
        # Shift displacements by one before the indexed wraparound.
        step=e.gather(cmd,[1]+[v+1 for v in row])
        if holds:
            step=e.choose(e.eq(e.read(holds[j]),one),one,step)
        prop.append(e.gather(e.add(old[j],step),[(i-1)%13 for i in range(15)]))
    hit=[zero]*6
    if mode:
        for j in range(6):
            for i in range(j):
                same=e.eq(prop[i],prop[j])
                hit[i]=e.choose(same,one,hit[i])
                hit[j]=e.choose(same,one,hit[j])
    y=zero
    for j,t in enumerate(prop):
        if mode==1:
            t=e.choose(e.eq(hit[j],one),old[j],t)
        if mode==2:
            e.write(holds[j],e.choose(e.eq(e.read(holds[j]),one),zero,hit[j]))
        e.write(sites[j],t)
        y=e.add(y,e.gather(e.add(t,window),WINDOW))
    vm=e.finish(y)
    raw=vm.dump()
    return dict(spec=spec,raw=raw,sha=digest(raw.encode()),bytes=len(raw),cells=len(vm.initial),
                nodes=len(vm.ops),charge=len(vm.ops)+sum(len(v[2])for v in vm.ops if v[0]=='gather'))
