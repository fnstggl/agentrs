"""Close a family of terminal functions under suffix tests. A column
of H contains each machine's response after a particular prefix.
A row is an output predicate of one machine after a particular suffix.
"""
from collections import deque
import numpy as np

def features(G,Y,N):
    # Each row is a 0/1 indicator for a terminal bit after a suffix.
    # Reverse preimages give all such rows. At most 2^n per component.
    blocks=[]
    for g,y,n in zip(G,Y,N):
        todo=[tuple(y[:n])]
        for r in todo:
            for a in range(2):
                t=tuple(r[d] for d in g[:n,a])
                if t not in todo: todo.append(t)
        blocks.append(np.array(todo,int))
    F=np.zeros((sum(map(len,blocks)),sum(N)),int)
    Gflat=np.zeros((2,sum(N)),int)
    start=np.zeros(sum(N),int)
    i=j=0
    for g,block in zip(G,blocks):
        m,n=block.shape
        F[i:i+m,j:j+n]=block
        Gflat[:,j:j+n]=g[:n].T+j
        start[j]=1
        i+=m
        j+=n
    return F,Gflat,start

def basis(G,Y,N):
    # A finite reachable subspace, built without the product.
    F,action,init=features(G,Y,N)
    probes=[(init,())]
    B=[]
    outputs=[]
    for x,w in probes:
        y=F@x
        if not B:
            independent=bool(y.any())
        else:
            independent=np.linalg.matrix_rank([*outputs,y])>len(B)
        if independent:
            B.append(w)
            outputs.append(y)
            for a in range(2):
                b=np.zeros_like(x)
                b[action[a,x.astype(bool)]]=1
                probes.append((b,w+(a,)))
    return B
