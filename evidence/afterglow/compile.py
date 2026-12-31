"""Decode fields, latch five light levels and optionally delay five taps."""
from bookflow.compile import Emitter
from .port import valid
from .records import digest


def emit(s):
    valid(s)
    m,rows,older=s
    e=Emitter()
    cmd=e.node('input')
    zero,one=e.literal(0),e.literal(1)
    drive=e.eq(e.gather(cmd,[1]*256+[0]*32),one)
    now=[e.cell() for _ in range(5)]
    past=[e.cell() for _ in older]
    blend=[((4-a)*h+8*a*bit+2)//4 for a in (1,2,3) for bit in (0,1) for h in range(9)]
    out=zero
    for j in range(5):
        old=e.read(now[j])
        route=[j]*8 if not m else [rows[0][j]]*8 if m==1 else [r[j] for r in rows]
        bit=e.gather(cmd,[(x>>i)&1 for i in route for x in range(32)]+[0]*32)
        if m<2:
            level=e.node('affine',bit,8,0)
        else:
            h=old
            if m==3:
                pair=e.add(old,e.read(past[older[j]]))
                h=e.gather(pair,[(i+1)//2 for i in range(17)])
                e.write(past[j],e.choose(drive,old,e.read(past[j])))
            base=e.gather(cmd,[18*(r[5+j]-1) for r in rows for _ in range(32)]+[0]*32)
            idx=e.add(e.add(base,e.node('affine',bit,9,0)),h)
            level=e.gather(idx,blend)
        e.write(now[j],e.choose(drive,level,old))
        mask=e.gather(cmd,[0]*256+[(v>>j)&1 for v in range(32)])
        out=e.add(out,e.choose(e.eq(mask,one),old,zero))
    vm=e.finish(out)
    raw=vm.dump()
    return dict(s=s,raw=raw,sha=digest(raw.encode()),bytes=len(raw),cells=len(vm.initial),
                nodes=len(vm.ops),charge=len(vm.ops)+sum(len(v[2]) for v in vm.ops if v[0]=='gather'))
