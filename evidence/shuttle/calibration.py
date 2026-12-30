"""Reference and observability checks on the registered development mechanisms."""
import json
from hashlib import sha256
from lab.graph import check,Program
from lab.shuttle import compile_rule,frame,fit
from .device import OPENING,operate,cases
from .dynamics import difference,transition


def states(u,kind):
    return tuple(u>>i&1 for i in range(8+int(kind=='memory')))


def verify(spec):
    kind,_,_,_,flip=spec
    raw=compile_rule(spec).dump()
    vm=Program.load(raw)
    check(compile_rule((*spec[:-1],1-flip)).dump()==raw)
    rows=[(u,xs,operate(spec,u,xs)) for u,xs in OPENING]
    head=fit(raw,rows)
    check(head==(flip,1-flip))
    for u in range(256):
        init=vm.initial
        for x in frame(u,(0,))[:-1]:
            init,_=vm.step(init,x)
        check(init==states(u,kind))
    tr=transition(spec).tolist()
    seen={i for i in range(256)}
    todo=[(i,i,()) for i in range(256)]
    for s,u,w in todo:
        for x,j in enumerate(tr[s]):
            z,y=vm.step(states(s,kind),x)
            check(z==states(j,kind))
            check(head[y]==operate(spec,u,w+(x,))[-1]==(j&1)^flip)
            if j not in seen:
                seen.add(j)
                todo.append((j,u,w+(x,)))
    check(len(seen)==len(tr))
    return dict(cells=len(vm.initial),nodes=len(vm.ops),size=len(raw.encode()),
                checked=3*len(seen),digest=sha256(raw.encode()).hexdigest())


def certificate(a,b):
    witness=difference(a,b)
    if witness is None:
        return None
    u,q=witness
    xs=q+(0,)*max(0,4-len(q))
    left,right=operate(a,u,xs),operate(b,u,xs)
    check(left[:len(q)-1]==right[:len(q)-1] and left[len(q)-1]!=right[len(q)-1])
    return dict(mask=u,steps=xs,at=len(q),left=left,right=right)


def run():
    result={}
    for g in range(8):
        group=cases(g)
        result[g]=dict(programs={k:verify(v) for k,v in group.items()},
                       witnesses={a+'-'+b:certificate(group[a],group[b]) for a,b in
                                  [('plain','memory'),('plain','load'),('memory','load')]})
    return result


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
