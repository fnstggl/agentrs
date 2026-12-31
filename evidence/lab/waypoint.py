"""A grammar of two-input references and three-input memory updates in D01."""
from itertools import product
from functools import lru_cache
from bookflow.compile import Emitter
from .graph import check
from .traverse import STEP

# For each of change and repeat, choose (prior or memory) for the
# comparison, then (memory, prior or current) for the pending write.
CODES=tuple(product(range(2),range(2),range(3),range(3)))


def same_reference(a,b):
    """Equivalence on all direction-repeat strings with independently named site visits."""
    seen=set()
    work=[(0,0,0,True)]
    while work:
        state=work.pop()
        if state in seen:
            continue
        seen.add(state)
        p,u,v,first=state
        for d in range(1 if first else 2):
            if (p,u)[a[d]]!=(p,v)[b[d]]:
                return False
            up=(u,p,3)[a[2+d]]
            vp=(v,p,3)[b[2+d]]
            group=[3,up,vp]
            work.append((0,group.index(up),group.index(vp),False))
    return True


@lru_cache(1)
def representatives():
    options=[]
    for code in CODES:
        if not any(same_reference(code,p) for p in options):
            options.append(code)
    return tuple(options)


def build(code,field):
    check(type(code) is list and all(type(i) is int for i in code) and tuple(code) in CODES)
    check(type(field) is list and len(field)==576 and all(type(i) is int and i in (0,1) for i in field))
    e=Emitter()
    token=e.node('input')
    first,pos,prior,memory,last=e.bank([0,0,0,0,4])
    boot=e.eq(e.read(first),e.literal(0))
    e.write(first,e.literal(1))
    cmd=e.choose(boot,e.literal(4),token)
    e.write(last,cmd)
    address=e.add(e.node('affine',e.read(pos),5,0),cmd)
    where=e.choose(boot,token,e.gather(address,STEP))
    e.write(pos,where)
    current=e.gather(where,field)
    prev=e.read(prior)
    mem=e.read(memory)
    e.write(prior,current)
    def choose(ops,a,b):
        if a==b:
            return ops[a]
        return e.choose(e.eq(e.read(last),cmd),ops[b],ops[a])
    ref=choose([prev,mem],*code[:2])
    pending=choose([mem,prev,current],*code[2:])
    e.write(memory,e.choose(boot,current,pending))
    return e.finish(e.choose(e.eq(current,ref),e.literal(1),e.literal(2)))
