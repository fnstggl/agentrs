"""Enumerate single-key explanations exactly. Balance is a separate restriction."""
from itertools import permutations,product
import numpy as np
from .records import require

RULE=np.array([[i,j,k,a,b] for i,j,k in permutations(range(8),3)
               for a,b in product(range(2),repeat=2)])
a,b,c,s,t=RULE.T[:,:,None]
pal=np.arange(256)
TABLE=np.where((pal>>a)&1,((pal>>b)&1)^s,((pal>>c)&1)^t).astype(np.int8)
CODES=np.arange(len(RULE))


def events(x):
    # Map each displayed reading to the pair (active key, originating setting).
    k=[]
    before=[]
    current=[]
    for word in x:
        stack=[(24,0)]
        for token,w in word:
            if token<24:
                stack[-1]=(token,w)
            elif token<48:
                stack.append((token-24,w))
            elif token==48:
                stack.pop()
            key,old=stack[-1]
            k.append(key)
            before.append(w if key==24 else old)
            current.append(w)
    return np.array(k),np.array(before),np.array(current)


def unpack(x,y):
    h=y[0][0]
    return (*events(x),np.asarray(y).ravel()^h)


def single(inp):
    _,_,v,y=inp
    miss=(((v[:,None]>>np.arange(8))&1)!=y[:,None]).sum(0)
    i=int(miss.argmin())
    return [0,[i]],int(miss[i])


def supports(inp):
    k,old,new,t=inp
    root=k==24
    if np.any(t[root]!=(new[root]&1)):
        return {}
    feasible={}
    for m,col in enumerate([old,new],1):
        sets=[]
        for j in range(24):
            pos=k==j
            match=(TABLE[:,col[pos]]==t[pos]).all(1)
            if not match.any():
                break
            sets.append(CODES[match])
        if len(sets)==24:
            feasible[m]=sets
    return feasible


def timing(feasible):
    require(feasible,'empty structural set')
    return max(feasible,key=lambda m:product_size(feasible[m]))


def product_size(choices):
    size=1
    for a in choices:
        size*=len(a)
    return size


def split(a):
    freq=TABLE[a].sum(0)
    return int(np.argmin(abs(2*freq-len(a))))
