"""Causal writes. A forecast leaves the graph one full token before feedback."""
from bookflow.compile import Emitter
from council.records import digest
from .port import check


def compile_rows(e,x,rows):
    # The response token updates memory at the PREVIOUS token's address.
    # After a response the address becomes the no-write sentinel.
    n=len(rows)
    key=e.gather(x,[j//2 for j in range(2*n)]+[n,n])
    prev=e.cell(n)
    e.write(prev,key)
    dest=e.read(prev)
    response=e.gather(x,[0]*(2*n)+[-1,1])
    values=e.bank([0]*n)
    e.store(values,dest,response)
    recent=e.bank([0]*n)
    zero=e.literal(0)
    for cell,(a,b,code) in zip(recent,rows,strict=True):
        ignore=e.gather(dest,[int(j!=a and j!=b) for j in range(n+1)])
        e.write(cell,e.choose(e.eq(ignore,zero),response,e.read(cell)))
    def field(j):
        return e.gather(key,[v[j] for v in rows]+[0])
    a=e.load(values,field(0))
    b=e.load(values,field(1))
    last=e.load(recent,key)
    ix=e.add(e.node('affine',a,3,4),b)
    agree=e.gather(ix,[a*b for a in (-1,0,1) for b in (-1,0,1)])
    mode=e.gather(key,[abs(v[2]) for v in rows]+[0])
    raw=zero
    for j,z in enumerate((last,agree,a,b),1):
        raw=e.choose(e.eq(mode,e.literal(j)),z,raw)
    return raw


def emit(spec):
    check(spec)
    key,rows=spec
    e=Emitter()
    x=e.node('input')
    if not rows:
        raw=e.literal(1)
        flips=[int(i==key) for i in range(10)]
    else:
        raw=compile_rows(e,x,rows)
        flips=[int(r[2]<0) for r in rows]
    positive=e.gather(x,[(i%2)^flips[i//2] for i in range(20)]+[1,1])
    out=e.choose(e.eq(positive,e.literal(1)),raw,e.node('affine',raw,-1,0))
    vm=e.finish(out)
    encoded=vm.dump()
    return dict(raw=encoded,sha=digest(encoded.encode()),spec=spec,bytes=len(encoded),
           cells=len(vm.initial),nodes=len(vm.ops),
           charge=len(vm.ops)+sum(len(w[2]) for w in vm.ops if w[0]=='gather'))
