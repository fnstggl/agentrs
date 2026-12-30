"""D01 compiler. No specialized opcode. One 6-bit bundle per step."""
import numpy as np
from lab.graph import Program,check

SEATS=np.array([13*(a//7+b//7)+(a%7+b%7) for a in range(49) for b in range(49)]).reshape(49,49)

def bundles(X):
    check(X.shape[1]==169 and ((X==0)|(X==1)).all())
    return (np.pad(X,((0,0),(0,5))).reshape(-1,29,6)@(1<<np.arange(6))).tolist()

def emit(spec):
    a,b,t=spec
    nodes=[['input']]
    def add(*args):
        nodes.append(list(args))
        return len(nodes)-1
    stream=[add('read',i) for i in range(28)]+[0]
    for i in range(28):add('write',i,stream[i+1])
    seen={}
    def bit(j):
        j=int(j)
        if j not in seen:
            seen[j]=add('gather',stream[j//6],[(x>>(j%6))&1 for x in range(64)])
        return seen[j]
    def vote(xs,m):
        x=xs[0]
        for u in xs[1:]:x=add('combine',x,u)
        return add('gather',x,[int(i>=m) for i in range(len(xs)+1)])
    if a is None:out=bit(84)
    else:
        out=vote([vote([bit(SEATS[i,j]) for i in a],t) for j in b],6-t)
    return Program(dict(nodes=nodes,initial=[0]*28,out=out)).dump()
