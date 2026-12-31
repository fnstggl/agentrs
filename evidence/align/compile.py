"""Build delayed states from individual stage inputs and incoming arcs."""
from bookflow.compile import Emitter
from council.records import digest
from .port import specification,PAIRS


def emit(spec):
    specification(spec)
    costs,indices=spec
    c=Emitter()
    x=c.node('input')
    zero=c.literal(0)

    def greater(a,b):
        # b + positive_part(a-b). Inputs here lie in -1..8.
        ix=c.add(a,c.node('affine',b,-1,9))
        return c.add(b,c.gather(ix,[max(0,j-9) for j in range(19)]))

    if not indices:
        y=c.choose(c.eq(x,c.literal(costs)),c.literal(1),zero)
    else:
        diagonal=y=zero
        for charge,idx in zip(costs,indices,strict=True):
            cell=c.cell()
            prior=c.read(cell)
            hit=c.gather(x,[int(a in PAIRS[idx]) for a in range(10)])
            carry=c.node('affine',prior,1,-1) if charge else prior
            y=greater(greater(y,carry),c.add(diagonal,hit))
            c.write(cell,y)
            diagonal=prior
    vm=c.finish(y)
    raw=vm.dump()
    return dict(raw=raw,sha=digest(raw.encode()),spec=spec,cells=len(vm.initial),
                nodes=len(vm.ops),bytes=len(raw),
                charge=len(vm.ops)+sum(len(a[2]) for a in vm.ops if a[0]=='gather'))
