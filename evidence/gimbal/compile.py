"""Generic D01 group product, a frame selector and an optional delayed switch."""
from itertools import permutations,product
import numpy as np
from bookflow.compile import Emitter
from .port import valid
from .records import digest


def tables():
    a=np.eye(3,dtype=np.int32)
    candidates=[a[:,p]*v for p in permutations(range(3)) for v in product((1,-1),repeat=3)]
    mat=np.stack([m for m in candidates if round(np.linalg.det(m))==1]).astype(np.int32)
    index={m.tobytes():i for i,m in enumerate(mat)}
    mul=np.array([[index[(m@n).tobytes()]for n in mat] for m in mat],np.int32)
    return mat.reshape(24,9),mul


READ,MUL=tables()


def emit(s):
    valid(s)
    m,p,f,c=s
    e=Emitter()
    cmd=e.node('input')
    current=e.cell()
    old=e.read(current)
    zero,one=e.literal(0),e.literal(1)
    def field(row):
        return e.gather(cmd,[k for k in [0]+row for _ in range(9)])
    a=field(p if m else list(range(1,13)))
    if m<2:
        hold=e.eq(e.gather(cmd,[1]*9+[0]*108),one)
        new=e.choose(hold,old,a)
    else:
        side=field(f)
        if m==3:
            cell=e.cell()
            t=e.read(cell)
            side=e.gather(e.add(side,t),(0,1,0))
            e.write(cell,e.gather(e.add(field(c),t),(0,1,0)))
        left=e.eq(side,one)
        u=e.choose(left,a,old)
        v=e.choose(left,old,a)
        new=e.gather(e.add(e.node('affine',u,24,0),v),MUL.ravel().tolist())
    e.write(current,new)
    idx=e.add(e.node('affine',new,9,0),e.gather(cmd,[i%9 for i in range(117)]))
    vm=e.finish(e.gather(idx,READ.ravel().tolist()))
    raw=vm.dump()
    return dict(s=s,raw=raw,sha=digest(raw.encode()),bytes=len(raw),cells=len(vm.initial),
                nodes=len(vm.ops),charge=len(vm.ops)+sum(len(v[2]) for v in vm.ops if v[0]=='gather'))
