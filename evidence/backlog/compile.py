"""Lower typed update inputs and signed readout to the shared integer VM."""
from bookflow.compile import Emitter
from council.records import digest
from .port import check


def emit(spec):
    check(spec)
    key,loads,writes,coef=spec
    e=Emitter()
    x=e.node('input')
    zero=e.literal(0)
    plus=e.literal(1)
    def times(a,b):
        return e.node('affine',a,b,0) if b!=1 else a
    if key>=0:
        raw=e.gather(x,[(-5 if i//2==key and key else 5)*(1 if i%2 else -1)
                     for i in range(28)]+[0,0])
    else:
        pending=e.cell()
        e.write(pending,e.gather(x,[loads[i//2]*(1 if i%2 else -1)
                                  for i in range(28)]+[0,0]))
        cells=e.bank([0]*3)
        bank=[zero,e.read(pending)]+[e.read(k) for k in cells]
        accept=e.eq(x,e.literal(29))
        deny=e.eq(x,e.literal(28))
        total=zero
        for j,(cell,c) in enumerate(zip(cells,coef)):
            current=bank[2+j]
            if c:
                total=e.add(total,times(current,c))
            previous=e.choose(deny,bank[writes[0][j]],current)
            e.write(cell,e.choose(accept,bank[writes[1][j]],previous))
        polarity=e.gather(x,[i%2 for i in range(30)])
        raw=e.choose(e.eq(polarity,plus),total,times(total,-1))
    vm=e.finish(raw)
    text=vm.dump()
    return dict(raw=text,spec=spec,sha=digest(text.encode()),cells=len(vm.initial),
                nodes=len(vm.ops),bytes=len(text),
                charge=len(vm.ops)+sum(len(a[2]) for a in vm.ops if a[0]=='gather'))
