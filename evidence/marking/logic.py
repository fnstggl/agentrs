"""Lower a directed acyclic expression with delayed stores to D01."""
from functools import lru_cache
import json
import numpy as np
from bookflow.compile import Emitter
from lab.graph import Program
from lab.integer_batch import run
from .records import require,digest,canonical


@lru_cache(12)
def field(j):
    return tuple((t>>j)&1 for t in range(4096))


def lower(tree):
    c=Emitter()
    line=c.node('input')
    zero,one=c.literal(0),c.literal(1)
    yes=lambda x:c.eq(x,one)
    def emit(z):
        if type(z) is int:
            require(0<=z<12,'column')
            return c.gather(line,field(z))
        require(type(z) in (list,tuple) and len(z)>1,'expression')
        op,*args=z
        a=[emit(w) for w in args]
        if op=='vote':
            require(len(a)<=5,'committee')
            n=a[0]
            for b in a[1:]:
                n=c.add(n,b)
            return c.gather(n,[int(2*j>len(a)) for j in range(len(a)+1)])
        if op=='not':
            x,=a
            return c.choose(yes(x),zero,one)
        if op=='past':
            x,=a
            cell=c.cell()
            old=c.read(cell)
            c.write(cell,x)
            return old
        x,y=a
        if op=='and':
            return c.choose(yes(x),y,zero)
        if op=='or':
            return c.choose(yes(x),one,y)
        if op in ('hold','track','cut','sham'):
            cell=c.cell()
            old=c.read(cell)
            carry=old
            if op!='hold':
                test=c.eq(zero,zero if op=='track' else one)
                carry=c.choose(test,zero,old) if op=='sham' else c.choose(test,old,zero)
            c.write(cell,c.choose(yes(x),one,c.choose(yes(y),zero,carry)))
            return old
        raise ValueError('operator')
    out=emit(tree)
    return Program.load(canonical(dict(initial=c.initial,nodes=c.nodes,out=out)).decode())


def expression(s):
    if len(s)==1:
        return int(s[0])
    law,*ids=s
    require(law in (0,1) and len(set(ids))==len(ids)==9,'structure')
    a,b,c,d=[['and',ids[j],['not',ids[j+1]]] for j in range(0,8,2)]
    p=['hold',a,b]
    truth=['hold',['and',p,c],d] if law==0 else ['and',p,['hold',c,d]]
    return ['and',truth,ids[8]]


def release(tree):
    vm=lower(tree)
    raw=vm.dump()
    code=json.loads(raw)
    # Factor out bit projections only. Validate decoded bytes again at grading.
    for op in code['nodes']:
        if op[0]=='gather' and len(op[2])==4096:
            op[2]=field_index(op[2])
    return dict(tree=tree,compact=code,sha=digest(raw.encode()),size=len(raw),
                nodes=len(vm.ops),cells=len(vm.initial),
                units=len(vm.ops)+sum(len(x[2]) for x in vm.ops if x[0]=='gather'))


def field_index(table):
    j=next(j for j in range(12) if table[1<<j])
    require(tuple(table)==field(j),'projection')
    return j


def restore(q):
    obj=q['compact']
    nodes=[['gather',a[1],list(field(a[2]))] if a[0]=='gather' and type(a[2]) is int
           else a for a in obj['nodes']]
    vm=Program(dict(obj,nodes=nodes))
    raw=vm.dump()
    require(len(raw)==q['size'] and digest(raw.encode())==q['sha'],'lock')
    return vm


def fit(q,x,y):
    z=run(restore(q),x)
    wrong=int((z!=np.asarray(y)).sum())
    flip=int(2*wrong>z.size)
    return dict(flip=flip,errors=min(wrong,z.size-wrong),train=digest(z.astype('uint8').tobytes()))


def choose(tree,x,y):
    q=release(tree)
    return dict(q,head=fit(q,x,y))
