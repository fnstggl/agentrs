"""Generate an integer dataflow. Only ordinary D01 ops remain at execution."""
from bookflow.compile import Emitter
from lab.graph import Program,check
from .records import canonical,digest


def build(sp,edit=None):
    check(edit in (None,'cut','sham'))
    check(type(sp) is list and len(sp)==2)
    c=Emitter()
    x=c.node('input')
    done=c.eq(c.gather(x,[0]*65+[1]*65),c.literal(1))
    bits=[]
    for j in range(12):
        lit=[0]+[1 if i&(1<<(j%6)) else -1 for i in range(64)]
        bits.append(c.gather(x,lit+[0]*65 if j<6 else [0]*65+lit))

    def sq(v,bound):
        return c.gather(c.add(v,c.literal(bound)),[i*i for i in range(-bound,bound+1)])

    def store(v):
        r=c.cell()
        z=c.read(r)
        c.write(r,c.choose(done,v,z))
        return z

    selected=next((i for i,z in enumerate(sp) if z[0]),None)

    def branch(index,m,t,w):
        check(type(m) is int and m in range(4) and type(t) is int)
        check(1<=t<=4 if m else t==0)
        check(len(w)==12 and all(type(a) is int and abs(a)<=8 for a in w))
        partial=c.literal(0)
        for s,b in zip(bits,w):
            partial=c.add(partial,c.node('affine',s,b,0))
        reg=c.cell()
        c.write(reg,c.choose(done,c.literal(0),partial))
        u=c.add(partial,c.read(reg))
        z=sq(u,96) if m in (0,1) else u
        old=z
        for _ in range(t):
            old=store(old)
        if m==0:
            return z
        if edit and index==selected:
            old=c.node('affine',old,int(edit=='sham'),0)
        if m==1:
            return c.add(z,old)
        return sq(c.add(z,c.node('affine',old,-1 if m==2 else 1,0)),192)

    f,g=(branch(i,*v) for i,v in enumerate(sp))
    out=c.add(f,c.node('affine',g,40000,0))
    return Program.load(canonical(dict(nodes=c.nodes,initial=c.initial,out=out)).decode())


def emit(sp,edit=None):
    vm=build(sp,edit)
    raw=vm.dump()
    return dict(sp=sp,raw=raw,sha=digest(raw.encode()),nodes=len(vm.ops),cells=len(vm.initial),
                work=len(vm.ops)+sum(len(z[2]) for z in vm.ops if z[0]=='gather'))
