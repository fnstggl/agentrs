"""Internal falsifier. Probe which future readouts gain and which disappear."""
from random import Random
import json
from itertools import product
from test_logic_basis import Logic,truth,whole,apply
from .logic_basis import emit,refit,rebase
from .graph import check


def labels(s,mask):
    return sum(v for i,v in enumerate(s) if mask&(1<<i))%2


def witness(raw):
    p=emit(raw)
    coordinates={(0,)*6:p.initial}
    queue=list(coordinates)
    for x in queue:
        for token in range(4):
            a=apply(x,token)
            y,b=p.step(coordinates[x],token)
            check(b==x[0])
            if a not in coordinates:
                coordinates[a]=y
                queue.append(a)
            check(coordinates[a]==y)
    check(len(set(coordinates.values()))==len(queue)==64)
    def basis(mapping):
        return {tuple(labels(mapping[s],m) for s in queue):m for m in range(1,64)}
    correct=basis({s:s for s in queue})
    candidate=basis(coordinates)
    keys={correct[v]:m for v,m in candidate.items() if v in correct}
    sparse=sorted(k for k,v in keys.items() if v.bit_count()==1)
    rng=Random(85)
    transfer=[]
    for i in range(6):
        words=[tuple(rng.choices(range(4),k=17)) for _ in range(32)]
        rows=[(w,truth(w)[i]) for w in words]
        transfer.append([whole(refit(raw,rows[:k]),i)[0] for k in (16,32)])
    return dict(bytes=len(p.dump()),nodes=len(p.ops),literal=sparse,parities=len(keys),
                refit16_32=transfer,parity_masks=keys,graph=json.loads(raw))


if __name__=='__main__':
    Logic.setUpClass()
    g,log=rebase(Logic.raw)
    print(json.dumps(dict(bill=Logic.bill,changes=log,before=witness(Logic.raw),after=witness(g)),indent=1))
