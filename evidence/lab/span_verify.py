"""Independent equivalence check on the D01 bytes, not the learner's coordinates."""
import json
from .graph import Program,check

def decode(raw):
    p=Program.load(raw)
    count=len(p.initial)
    check(p.initial==(0,)*count and count>=1)
    ops=p.ops
    check(ops[0]==('input',))
    i=1
    tables=[]
    total=None
    for b in range(count):
        check(ops[i:i+3]==(('read',b),('affine',i,2,0),('combine',i+1,0)))
        check(ops[i+3][:2]==('gather',i+2) and ops[i+4]==('write',b,i+3))
        check(ops[i+5][:2]==('gather',i))
        edges=ops[i+3][2]
        y=ops[i+5][2]
        check(len(edges)==2*len(y) and max(edges)<len(y) and min(edges)>=0)
        check(set(y)<={0,1})
        tables.append((edges,y))
        if b:
            check(ops[i+6]==('combine',total,i+5))
            total=i+6
        else:
            total=i+5
        i=total+1
    check(p.out==len(ops)-1==i and ops[i]==('gather',total,tuple(j%2 for j in range(count+1))))
    return tables

def exact(tables,g,y):
    """Return an explicit separating word or None. Highest-bit elimination
    on the direct sum of *emitted VM blocks* and an independent target.
    Explores a basis, not an unbounded Cartesian traversal.
    """
    A=tables+[(tuple(x for row in g for x in row),y)]
    limits=[]
    pos=0
    for e,b in A:
        limits.append(pos)
        pos+=len(b)
    basis={}
    todo=[((0,)*len(A),())]
    for s,w in todo:
        v=0
        z=0
        for i,j in enumerate(s):
            v|=1<<(limits[i]+j)
            z^=A[i][1][j]
        if z:return w
        while v:
            p=v.bit_length()
            if p not in basis:
                basis[p]=v
                for a in (0,1):
                    todo.append((tuple(A[i][0][2*j+a] for i,j in enumerate(s)),w+(a,)))
                break
            v^=basis[p]
    return None
