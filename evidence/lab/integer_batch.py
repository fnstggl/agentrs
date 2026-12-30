"""Strict parallel application of D01 to equal-length words, with overflow checks."""
import numpy as np
from .graph import Program,check


def run(vm,words):
    check(isinstance(vm,Program))
    x=np.asarray(words)
    check(x.ndim==2 and x.dtype.kind=='i' and 1<=x.shape[1]<=4096 and 0<len(x))
    x=x.astype(np.int64)
    check(x.min()>=-2**31 and x.max()<2**31)
    ops=[(op,(a[0],np.array(a[1],np.int64)) if op=='gather' else a) for op,*a in vm.ops]
    state=list(map(np.int64,vm.initial))
    result=[]
    for cmd in x.T:
        later=state.copy()
        v=[]
        for op,a in ops:
            if op=='input':
                y=cmd
            elif op=='constant':
                y=np.int64(a[0])
            elif op=='read':
                y=state[a[0]]
            elif op=='write':
                later[a[0]]=v[a[1]]
                y=None
            elif op=='compare':
                y=v[a[0]]==v[a[1]]
            elif op=='select':
                y=np.where(v[a[0]],v[a[1]],v[a[2]])
            elif op=='combine':
                y=v[a[0]]+v[a[1]]
                check(np.min(y)>=-2**31 and np.max(y)<2**31)
            elif op=='gather':
                idx=v[a[0]]
                check(np.min(idx)>=0 and np.max(idx)<len(a[1]))
                y=a[1][idx]
            else:
                check(op in ('affine','repeat'))
                y=v[a[0]]
                for _ in range(1 if op=='affine' else a[3]):
                    y=y*a[1]+a[2]
                    check(np.min(y)>=-2**31 and np.max(y)<2**31)
            v.append(y)
        result.append(np.broadcast_to(v[vm.out],(len(x),)))
        state=later
    return np.stack(result,1)
