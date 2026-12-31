"""Emit the chosen structure. The deployment machine reads just the token stream."""
from lab.graph import check
from bookflow.compile import Emitter
from .records import digest

BITS=[tuple((v>>j)&1 for v in range(1024)) for j in range(10)]


def emit(spec):
    m,p=spec
    c=Emitter()
    phase,end=c.clock(3)
    current=c.node('input')
    z,o=c.literal(0),c.literal(1)
    chunks=[c.latch(c.eq(phase,t),current) for t in (z,o)]+[current]
    prior={}

    def bit(j):
        check(type(j) is int and 0<=j<60)
        if j<30:
            return c.gather(chunks[j//10],BITS[j%10])
        if j not in prior:
            prior[j]=c.latch(end,bit(j-30))
        return prior[j]

    def choose(q,a,b):
        return c.choose(c.eq(q,o),a,b)

    def tree(t):
        if type(t) is int:
            check(t in (0,1))
            return c.literal(t)
        j,a,b=t
        return choose(bit(j),tree(a),tree(b))

    if m==0:
        check(len(p)==1 and p[0]<30)
        out=bit(p[0])
    elif m==3:
        out=tree(p)
    else:
        check(m in (1,2) and sorted(p)==list(range(30)))
        s=[o]*3
        for i in range(5):
            a=[bit(j) for j in p[6*i:6*i+6]]
            if i:
                a=[choose(s[j//2],v,z) for j,v in enumerate(a)]
            s=[choose(a[j],o,a[j-1]) for j in (0,2,4)]
            if i==1 and m==2:
                s=[c.latch(end,v) for v in s]
        out=choose(s[0],o,choose(s[1],o,s[2]))
    vm=c.finish(out)
    raw=vm.dump()
    return dict(raw=raw,sha=digest(raw.encode()),spec=spec,bytes=len(raw),
                nodes=len(vm.ops),cells=len(vm.initial),
                charge=len(vm.ops)+sum(len(op[-1]) for op in vm.ops if op[0]=='gather'))
