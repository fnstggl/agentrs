"""Evaluator-only functional comparisons against the registered source."""
from functools import lru_cache
import numpy as np
from lab.graph import check,Program
from work.route import digest
from . import equivalence as eq
from .compile import encode,build
from .local import ORIGINAL


def sentinel():
    # Change exactly one output by 1 modulo 8. The conserved sum must change.
    import json
    data=json.loads(build(ORIGINAL).dump())
    n=len(data['nodes'])
    z=data['out']
    data['nodes'].extend([['input'],['constant',65],['compare',n,n+1],
                          ['gather',z,[(i+1)%8 for i in range(8)]],['select',n+2,n+3,z]])
    data['out']=n+4
    return Program(data)


def functional_key(spec):
    # Pre-switch monotone Boolean functions encoded in the conventional
    # completion solver. Validate monotonicity and conservation first.
    v=spec['table']
    check(len(v)==256 and all(0<=x<=255 and x.bit_count()==m.bit_count() for m,x in enumerate(v)))
    check(all(x&~v[m|1<<i]==0 for m,x in enumerate(v) for i in range(8)))
    tables=[sum(((x>>i)&1)<<m for m,x in enumerate(v)) for i in range(8)]
    out=[(x,x,0) for x in tables]
    used=set()
    for i,j in spec['lag']:
        check(i!=j and {i,j}.isdisjoint(used))
        used.update([i,j])
        x,y=tables[i],tables[j]
        event=x&~y
        if event:
            out[i]=x,y,event
            out[j]=y,x,event
    return 0,tuple(out)


def masks(waves):
    a=np.asarray(waves)[:,-2:]
    bits=(a[:,:,None,:]>=np.arange(1,8)[None,None,:,None])
    return np.packbits(bits,axis=3,bitorder='little')[:,:,:,0].transpose(1,0,2)


@lru_cache(4096)
def unpack(x):
    return np.unpackbits(np.frombuffer(x.to_bytes(32,'little'),np.uint8),bitorder='little')


def forecast(key,queries):
    a,b=queries
    replies=[]
    for x,y,e in key[1]:
        tables=np.where(unpack(e)[a].any(1)[:,None],unpack(y)[b],unpack(x)[b])
        replies.append(tables.sum(1,dtype=np.uint8))
    return np.stack(replies,axis=1)


def compare(vm,key,true,queries,head,scores):
    y=forecast(key,queries)
    check(digest((7-y if head else y).tobytes())==scores['pred'])
    p,dp=eq.risk(key,true)
    t,dt=eq.risk(key,true,True)
    q=eq.separate(key,true,rich=True)
    check((q is None)==(t==0))
    check((p==0)==(eq.permutation_key(key)==eq.permutation_key(true)))
    if q is not None:
        reply=eq.response(key,*q)
        check(reply==vm.run(encode(q))[-8:] and reply!=eq.response(true,*q))
    return dict(iid=[p,dp],ties=[t,dt],witness=q)
