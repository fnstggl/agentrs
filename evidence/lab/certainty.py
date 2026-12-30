"""Terminal-only controller induction. Two legal commands, two output symbols.
Generate transitions with canonical first-visit naming. No expert graph IDs.
"""
from itertools import product
from collections import deque
import numpy as np

def graphs(n):
    # If state s has not yet been reached before its outgoing edges are
    # considered, the partial graph cannot be BFS numbered and accessible.
    def grow(edges,last):
        if len(edges)==2*n:
            yield edges
        elif len(edges)//2<=last:
            for d in range(min(n,last+2)):
                yield from grow(edges+(d,),max(last,d))
    yield from grow((),0)

def generate(max_states):
    """Distinct terminal behaviors of all accessible minimal machines.

    Refinement for n-2 steps suffices after a nonconstant binary partition.
    """
    sizes=[]
    machines=[]
    heads=[]
    for n in range(1,max_states+1):
        g=np.array(list(graphs(n)),np.int16).reshape(-1,n,2)
        labels=np.array(list(product((0,1),repeat=n)),np.int16)
        for y in labels:
            if n>1 and y.min()==y.max(): continue
            equivalent=np.broadcast_to(y[:,None]==y[None,:],(len(g),n,n)).copy()
            b=np.arange(len(g))[:,None,None]
            for _ in range(n-2):
                old=equivalent.copy()
                for j in (0,1):
                    equivalent &= old[b,g[:,:,None,j],g[:,None,:,j]]
            keep=g[equivalent.sum((1,2))==n]
            machines.append(np.pad(keep,((0,0),(0,max_states-n),(0,0))))
            heads.append(np.tile(np.pad(y,(0,max_states-n)),(len(keep),1)))
            sizes.extend([n]*len(keep))
    return np.concatenate(machines),np.concatenate(heads),np.array(sizes)

def words(depth):
    return [w for length in range(depth+1) for w in product(range(2),repeat=length)]

def responses(G,Y,depth):
    # Heap index of word w is binary 1w minus one.
    B=np.arange(len(G))
    states=np.zeros((len(G),2**(depth+1)-1),np.uint8)
    for j in range(2**depth-1):
        states[:,2*j+1:2*j+3]=G[B,states[:,j]]
    return Y[B[:,None],states].astype(np.uint8),states

def joint(G,limit):
    """Shortest access sequences and the reachable product transition graph.
    Return None if and only if no deterministic graph under limit can
    preserve every terminal behavior by changing only its output table.
    Input components must be accessible and minimal.
    """
    if len(G)==0: raise ValueError("empty version space")
    start=(0,)*len(G)
    st=[start]
    idx={start:0}
    access=[()]
    t=[]
    for i,s in enumerate(st):
        row=[]
        for u in (0,1):
            q=tuple(int(g[p,u]) for g,p in zip(G,s))
            if q not in idx:
                if len(st)==limit:return None
                idx[q]=len(st)
                st.append(q)
                access.append(access[i]+(u,))
            row.append(idx[q])
        t.append(row)
    return t,access

def bins(D,levels):
    v={():np.arange(len(D))}
    for j in levels:
        nv={}
        for k,r in v.items():
            x=D[r,j].astype(bool)
            for a,s in enumerate((r[~x],r[x])):
                if len(s): nv[k+(a,)]=s
        v=nv
    return v
