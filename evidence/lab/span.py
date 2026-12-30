"""Exact terminal response span. Binary arithmetic, no floating rank tolerance."""
from collections import deque

class Span:
    def __init__(self):
        self.rows={}
        self.access=[]

    def reduce(self,x):
        z=0
        for p,(v,c) in self.rows.items():
            if x&p:
                x ^= v
                z ^= c
        return x,z

    def add(self,x,w):
        v,c=self.reduce(x)
        if not v:
            return False
        self.rows[v&-v]=v,c^(1<<len(self.rows))
        self.access.append(w)
        return True

def closure(g,y,paid=()):
    """The reachable linear span of the concatenated one-hot states is
    invariant under both letters. Project its basis to terminal vectors.
    Include the common row first so additional probes pay only for new rank.
    """
    out=Span()
    k=len(g)
    for w,b in paid:
        if b:
            out.add((1<<k)-1,w)
            break
    width=len(g[0])
    seen=Span()
    queue=deque([([0]*k,())])
    while queue:
        s,w=queue.popleft()
        v=sum(1<<(width*i+j) for i,j in enumerate(s))
        if seen.add(v,w):
            out.add(sum(int(y[i][j])<<i for i,j in enumerate(s)),w)
            if len(out.rows)==k:
                break
            for a in range(2):
                queue.append(([g[i][j][a] for i,j in enumerate(s)],w+(a,)))
    return out
