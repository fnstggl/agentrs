"""A bit-valued AST in the original D01 virtual machine. No answer lookups."""
from functools import lru_cache
import numpy as np
from lab.graph import Program
from lab import scoped

def rebind(t, bind):
    if type(t) is int:
        return int(bind[t])
    return (t[0], *(rebind(q,bind) for q in t[1:]))

def leaves(t):
    return [t] if type(t) is int else sum([leaves(c) for c in t[1:]],[])

def value(t,X):
    if type(t) is int:
        return X[:,t]
    a=value(t[1],X)
    if t[0]=='!':
        return 1-a
    b=value(t[2],X)
    return {'&':np.bitwise_and,'|':np.bitwise_or,'^':np.bitwise_xor}[t[0]](a,b)

def pos(t):
    """Normalize inversions into the allowed scoped ops and an output flip."""
    if type(t) is int:
        return t, False
    a,i=pos(t[1])
    if t[0]=='!':
        return a,not i
    b,j=pos(t[2])
    if t[0]=='^':
        return ('^',a,b), i!=j
    flip=t[0]=='|'
    i,j=i!=flip,j!=flip
    op={ (0,0):'&',(1,1):'|',(0,1):'-',(1,0):'>'}[i,j]
    return (op,a,b), (i and j)!=flip

@lru_cache(None)
def compile_graph(t,d):
    # The 6-bit adapter already implements nested save/restore with named edit inputs.
    # Canonical orientation in both adapters. The readout alone supplies polarity.
    if d==6:
        return scoped.compile_vm(pos(t)[0])
    if d!=10:
        raise ValueError('unknown interface')
    nodes=[['input'],['constant',0],['constant',1]]
    refs={d-1:0}
    def put(*args):
        nodes.append(list(args))
        return len(nodes)-1
    for r in range(d-1):
        refs[d-2-r]=put('read',r)
        put('write',r,refs[d-1-r])
    @lru_cache(None)
    def emit(u):
        if type(u) is int:
            return refs[u]
        i=emit(u[1])
        if u[0]=='!':
            return put('affine',i,-1,1)
        j=emit(u[2])
        if u[0]=='^':
            return put('select',put('compare',i,j),1,2)
        if u[0]=='&':
            return put('select',put('compare',i,2),j,1)
        if u[0]!='|':
            raise ValueError('unknown op')
        return put('select',put('compare',i,2),2,j)
    out=emit(t)
    if pos(t)[1]:
        out=put('affine',out,-1,1)
    return Program(dict(initial=[0]*(d-1),nodes=nodes,out=out)).dump()

def factor(bits,k):
    """Synthesize a reduced expression by cofactor expansion. Discard equal
    branches. Search variable order to minimize primitive occurrences. Only
    &, |, ^, inversion and sensor leaves are emitted. No dispatch at runtime."""
    @lru_cache(None)
    def gen(b,cols):
        if len(set(b))==1:
            return b[0]==1
        best=None
        for i,j in enumerate(cols):
            rest=cols[:i]+cols[i+1:]
            a=gen(tuple(z for h,z in enumerate(b) if not h>>i&1),rest)
            c=gen(tuple(z for h,z in enumerate(b) if h>>i&1),rest)
            if a==c and type(a)==type(c): t=a
            elif type(a) is bool and type(c) is bool: t=('!',j) if a else j
            elif type(a) is bool: t=('|',('!',j),c) if a else ('&',j,c)
            elif type(c) is bool: t=('|',j,a) if c else ('&',('!',j),a)
            elif c==('!',a) or a==('!',c): t=('^',j,a)
            else: t=('|',('&',('!',j),a),('&',j,c))
            if best is None or len(leaves(t))<len(leaves(best)): best=t
        return best
    t=gen(tuple(map(int,bits)),tuple(range(k)))
    if type(t) is bool:
        return ('!',('^',0,0)) if t else ('^',0,0)
    return t
