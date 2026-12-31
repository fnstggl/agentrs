"""Seven delayed heights, optional contact keys. No job or answer table."""
from bookflow.compile import Emitter
from .port import valid,BASE
from .records import digest


def emit(s):
    valid(s)
    mode,rows=s
    profiles=[BASE]+(rows if mode else [BASE]*11)
    e=Emitter()
    cmd=e.node('input')
    heights=[e.cell()for _ in range(7)]
    keys=[e.cell()for _ in range(7)] if mode==3 else []
    if keys:
        bottom=e.gather(cmd,[3*r[6]for r in profiles for _ in range(10)])
        top=e.gather(cmd,[r[7] for r in profiles for _ in range(10)])
    zero=e.literal(0)
    best=zero
    writes=[]
    for j,cell in enumerate(heights):
        rises=[]
        contact=[]
        for u in range(120):
            i,p=divmod(u,10)
            location=j-p//2
            h=2-location if u%2 else location
            rises.append(profiles[i][h+3]-2 if 0<=h<3 else 0)
            contact.append(2-profiles[i][h] if 0<=h<3 else 0)
        rise=e.gather(cmd,rises)
        empty=e.eq(rise,zero)
        value=e.add(e.read(cell),e.gather(cmd,contact))
        if keys:
            old=e.read(keys[j])
            bump=e.gather(e.add(bottom,old),[0,0,0,0,0,1,0,1,0])
            e.write(keys[j],e.choose(empty,old,top))
            value=e.add(value,bump)
        # Offset by two to admit negative rises at a single contact.
        value=e.choose(empty,zero,value)
        difference=e.add(value,e.node('affine',best,-1,100))
        best=e.add(best,e.gather(difference,[max(0,a-100)for a in range(201)]))
        writes.append((empty,rise))
    for j,(skip,rise) in enumerate(writes):
        cell=heights[j]
        e.write(cell,e.choose(skip,e.read(cell),e.add(best,rise)))
    crown=e.gather(cmd,[max(v[3:6])-2 for v in profiles for _ in range(10)])
    vm=e.finish(e.add(best,crown))
    raw=vm.dump()
    return dict(s=s,raw=raw,sha=digest(raw.encode()),bytes=len(raw),cells=len(vm.initial),
                nodes=len(vm.ops),charge=len(vm.ops)+sum(len(v[2])for v in vm.ops if v[0]=='gather'))
