"""Conventional exact tree search by dynamic programming over equivalent subproblems."""
from functools import lru_cache
import numpy as np
from memory import B,D,branch,apply

def solve(x,y,ledger):
    # No prior operation or assignment restriction beyond binary field tests.
    masks=[int.from_bytes(np.packbits(b,bitorder='little').tobytes(),'little') for b in B[x].T]
    z=int.from_bytes(np.packbits(y,bitorder='little').tobytes(),'little')
    @lru_cache(None)
    def opt(u):
        if not u&z:
            return 0,0
        if u&z==u:
            return 0,1
        cost=10**6
        answer=None
        for j,m in enumerate(masks):
            ledger['exact_splits']+=1
            k=m&u
            if not k or k==u:
                continue
            left,l=opt(u^k)
            if 1+left>=cost:
                continue
            right,r=opt(k)
            if left+right+1<cost:
                answer=branch(j,l,r)
                cost=left+right+1
                if cost==1:
                    break
        return cost,answer
    try:
        cost,t=opt((1<<len(x))-1)
        ledger['dp_states']+=opt.cache_info().currsize
        if not (apply(t,x)==y).all():
            raise ValueError('inexact tree')
        return t
    finally:
        opt.cache_clear()
