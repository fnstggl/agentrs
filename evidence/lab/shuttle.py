"""Engineering library and generic cold two-output fit for short calibration runs."""
from bookflow.compile import Emitter
from lab.graph import Program,check


def validate(rule):
    kind,p,key,control,flip=rule
    check(len(p)==3 and all(len(z)==8 and all(type(x) is int for x in z)
                             and sorted(z)==list(range(8)) for z in p))
    check(all(type(v) is int for v in (key,control,flip)) and flip in (0,1))
    check((kind=='plain' and key==control==-1) or
          (kind=='memory' and 0<=key<3 and 0<=control<3 and key!=control) or
          (kind=='load' and 0<=key<3 and 0<=control<8))


def compile_rule(rule):
    """One bit per carrier plus an optional latch. No coding stored."""
    validate(rule)
    kind,p,key,control,_=rule
    e=Emitter()
    x=e.node('input')
    zero=e.literal(0)
    one=e.literal(1)
    active=[e.eq(x,e.literal(j)) for j in range(3)]
    loading=e.eq(e.gather(x,[0,0,0,1,1]),one)
    incoming=e.gather(x,[0,0,0,0,1])
    old=[e.read(e.cell(0)) for _ in range(8)]
    if kind=='memory':
        latch=e.cell(0)
        prev=e.read(latch)
        enabled=e.eq(prev,one)
        e.write(latch,e.choose(active[control],e.choose(enabled,zero,one),prev))
    elif kind=='load':
        enabled=e.eq(old[control],one)
    after=[]
    for i in range(8):
        options=[old[z[i]] for z in p]
        if key>=0:
            options[key]=e.choose(enabled,old[p[key].index(i)],options[key])
        source=e.choose(active[0],options[0],e.choose(active[1],options[1],options[2]))
        shifted=old[i+1] if i<7 else incoming
        nxt=e.choose(loading,shifted,source)
        after.append(nxt)
        e.write(i,nxt)
    return e.finish(after[0])


def frame(u,xs):
    check(type(u) is int and 0<=u<256 and type(xs) is tuple and 1<=len(xs)<=4088)
    check(all(type(x) is int and 0<=x<3 for x in xs))
    return tuple(3+(u>>i&1) for i in range(8))+xs


def fit(raw,rows):
    vm=Program.load(raw)
    check(raw==vm.dump())
    counts=[[0,0],[0,0]]
    for u,xs,ys in rows:
        check(len(xs)==len(ys)==4)
        for z,y in zip(vm.run(frame(u,xs))[8:],ys,strict=True):
            check(z in (0,1) and type(y) is int and y in (0,1))
            counts[z][y]+=1
    return tuple(int(b>a) for a,b in counts)


def infer(vm,head,u,xs):
    return tuple(head[z] for z in vm.run(frame(u,xs))[8:])
