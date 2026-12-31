"""Compositional proof and complete measured replay of the shift-register DAG."""
from functools import lru_cache
from itertools import combinations
import numpy as np
from snap.review.read_machine import Machine
if __package__:
    from .read_world import binary,clean,require,validate
else:
    from read_world import binary,clean,require,validate

BOTTOM=[min(i,j) for i in range(8)for j in range(8)]
TOP=[max(i,j) for i in range(8)for j in range(8)]


@lru_cache(None)
def masks(m):
    # One bit per valuation of the m distinct input thresholds.
    x=np.arange(1<<m)
    return [int.from_bytes(np.packbits((x>>i)&1).tobytes(),'big')for i in range(m)]


def majority(xs):
    test=0
    for q in combinations(xs,1+len(xs)//2):
        tmp=q[0]
        for v in q[1:]:
            tmp&=v
        test|=tmp
    return test


def proof(vm,s):
    """Prove output equality on arbitrary histories via all binary thresholds."""
    validate(s)
    relevant=sum(s,[])
    require(vm.q==[0]*vm.n and vm.n==max(relevant))
    require(set(vm.stores)==set(range(vm.n)))
    for i in range(vm.n):
        require(vm.ops[vm.stores[i]]==(('read',i-1)if i else ('input',)),'shift')
    patterns=dict(zip(relevant,masks(len(relevant)),strict=True))
    expected=majority([majority([patterns[i]for i in g])for g in s])
    value={}
    scaled={}
    pair={}
    for i,(op,*v)in enumerate(vm.ops):
        if op in ('input','read'):
            age=0 if op=='input'else v[0]+1
            if age in patterns:
                value[i]=patterns[age]
        elif op=='affine':
            a,m,b,r=v
            require((m,b,r)==(8,0,1)and a in value)
            scaled[i]=value[a]
        elif op=='combine':
            a,b=v
            if a in value:
                a,b=b,a
            require(a in scaled and b in value)
            pair[i]=scaled[a],value[b]
        elif op=='gather':
            index,table=v
            require(index in pair)
            a,b=pair[index]
            lookup=table.tolist()
            require(lookup in (TOP,BOTTOM),'min/max table')
            value[i]=(a|b)if lookup==TOP else (a&b)
        else:
            require(op=='write','unexpected operation')
    require(vm.out in value and value[vm.out]==expected,'all-pattern output')
    return 1<<len(relevant)


def execute(vm,s,x,tests):
    """Use entire shift invariant to vectorize all ticks including warmup."""
    examples=[np.asarray(w,dtype='i8')for w in [x,*tests]]
    require([w.shape[1]for w in examples]==[35,63,63])
    stream=[]
    for w in examples:
        z=np.pad(w,((0,0),(0,0)))if not vm.n else np.pad(w,((0,0),(vm.n,0)))
        stream.append(np.lib.stride_tricks.sliding_window_view(z,vm.n+1,axis=1)
                      [:,:,::-1].reshape(w.size,vm.n+1))
    rows=np.vstack(stream).T
    state,level=vm.step(rows[0],rows[1:])
    require(np.array_equal(state,rows[:-1]),'state')
    pieces=[]
    for w,y in zip(examples,np.split(level,np.cumsum([a.size for a in examples[:-1]])),strict=True):
        actual=y.reshape(w.shape)
        require(np.array_equal(actual,clean(s,w,start=0)),'VM versus order statistic')
        pieces.append(actual[:,31:])
    return pieces[0],np.vstack(pieces[1:]).ravel()


def inspect(body,x,tests):
    require(body["raw"]==lower(body["s"]),"canonical graph")
    vm=Machine(body['raw'])
    s=body['s']
    require(all(body[k]==v for k,v in vm.metadata.items()),'metadata')
    valuations=proof(vm,s)
    paid,raw=execute(vm,s,x,tests)
    return valuations,paid,raw


def lower(s):
    """Canonical comparator network with structural interning of common affine nodes."""
    validate(s)
    loc={}
    def use(*entry):
        return loc.setdefault(entry,len(loc))
    ages=[use('input')]
    for age in range(max(sum(s,[]))):
        use('write',age,ages[-1])
        ages.append(use('read',age))
    def median(ids):
        ordered=[]
        for node in ids:
            for i in reversed(range(len(ordered))):
                index=use('combine',use('affine',ordered[i],8,0),node)
                lo=use('gather',index,tuple(BOTTOM))
                hi=use('gather',index,tuple(TOP))
                ordered[i],node=hi,lo
            ordered.insert(0,node)
        return ordered[len(ordered)//2]
    stages=[median([ages[i]for i in group])for group in s]
    output=median(stages)
    return binary(dict(nodes=list(loc),out=output,initial=[0]*(len(ages)-1))).decode()
