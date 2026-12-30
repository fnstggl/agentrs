"""Factor the public law by first sources, then join only compatible motions."""
from collections import Counter
import ctypes as ct
from functools import lru_cache
import os

import numpy as np
from lab.graph import check
if __package__:
    from . import coverage as cov
else:
    import coverage as cov


@lru_cache(1)
def _native():
    f=ct.CDLL(os.environ["SHUTTLE_JOIN_LIB"]).shuttle_join
    f.argtypes=[ct.c_void_p]*7
    f.restype=ct.c_int
    return f


def solve(rows,count=64,budget=6_000_000):
    """Return complete fitting programs. A bound never certifies infeasibility."""
    check(type(count) is int and 1<=count<=65536 and
          type(budget) is int and 1<=budget<=10**9)
    flip,data=cov._data(rows)
    stats=Counter()
    stats.update(permutation_cells=8*40320,branch_limit=2048)
    blocks=cov._space(data,stats,stats["branch_limit"])
    table,inv,moves,cells=cov._universe()
    labels=("plain","memory","load")
    keys=("work","unary","pairs","triples","conditions","moves","found","intersections")
    packed=np.array([[u,*w,l[2],l[3]] for u,w,l in data],np.int32)
    out=np.empty((count,3),np.int32)
    results=[]
    ss=sorted(blocks,key=lambda q:q[-1])
    encoded={}
    stop="branches" if stats["truncated"] else "complete"
    for k,s,t,origin,reverse,bits,mass in ss:
        domains=[]
        for group in bits:
            if group not in encoded:
                encoded[group]=cov._decode(group)
            domains.append(encoded[group])
        options=np.concatenate(domains)
        stats["domain_ids"]+=len(options)
        plan=np.array([len(data),k,s,t,*origin,reverse,*map(len,domains),
                       budget-stats["work"],count-len(results)],np.int32)
        counters=np.zeros(8,np.int64)
        status=_native()(*(arr.ctypes.data for arr in (moves,inv,packed,plan,options,out,counters)))
        check(status in (0,1,2))
        stats.update(dict(zip(keys,counters.tolist(),strict=True)))
        stats["examined"]+=1
        for ids in out[:int(counters[6])]:
            p=tuple(tuple(table[i].tolist()) for i in ids)
            results.append((labels[k],p,s,t,flip))
        if status:
            stop=("","work","count")[status]
            break
    stats.update(steps=stats["moves"]+stats["conditions"],models=len(results))
    return results,dict(stats,complete=stop=="complete",stop=stop)
