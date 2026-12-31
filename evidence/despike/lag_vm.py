"""Exact D01 vectorization for a shift register feeding an acyclic circuit.

A write can only delay a raw sample or another cell. Reject feedback,
missing drivers and arbitrary state before evaluating even one row.
All registers initially contain zero. Recompute the delay of each read
from its actual write dependency, not from the proposed age numbers.
"""
import numpy as np
from .records import require


def run(vm,words):
    x=np.asarray(words,dtype=np.int64)
    require(0<len(x) and x.ndim==2 and x.shape[1]>=32 and
            (x>=0).all() and (x<=7).all() and not any(vm.initial),'vm input')
    write={a[0]:a[1] for op,*a in vm.ops if op=='write'}
    require(set(write)==set(range(len(vm.initial))),'registers')
    v=[]
    for op,*a in vm.ops:
        if op=='read':
            j=a[0]
            n=0
            while True:
                n+=1
                require(n<=31,'delay')
                parent=vm.ops[write[j]]
                if parent[0]=='input':
                    break
                require(parent[0]=='read','driver')
                j=parent[1]
            value=x[:,31-n:x.shape[1]-n]
        elif op=='input':
            value=x[:,31:]
        elif op=='write':
            value=None
        elif op=='affine':
            value=v[a[0]]*a[1]+a[2]
        elif op=='combine':
            value=v[a[0]]+v[a[1]]
        elif op=='gather':
            i=v[a[0]]
            require(i.min()>=0 and i.max()<len(a[1]),'index')
            value=np.asarray(a[1],dtype=np.int64)[i]
        else:
            raise ValueError('operation outside delay subset')
        if op in ('affine','combine'):
            require(value.min()>=-2**31 and value.max()<2**31,'overflow')
        v.append(value)
    return v[vm.out]
