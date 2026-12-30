"""Challenge a retained computation's binding, with no access to the host.
Return a shortest distinguishing continuation using the accessible states
of the moved component and the ordinary cell it displaces. All other outputs
cancel. This is a counterexample constructor, not an additional learner run.
"""
from collections import deque
import numpy as np

def controls(x,z,bits=16):
    """Return the smallest action in each joint event class."""
    w=np.arange(1<<bits,dtype=np.int64)
    def cls(pair):
        a,b=pair
        if not (0<a<len(w) and 0<b<len(w) and a&b):raise ValueError('invalid guards')
        return ((w&a)==a).astype(int)+2*((w&b)==0)
    joint=cls(x)*3+cls(z)
    return [(int(w[i]),int(joint[i]//3),int(joint[i]%3)) for i in sorted(np.unique(joint,return_index=True)[1])]

def move(model,locus,bits=16):
    G,old,(table,lamp)=model
    if not (0<=old<len(G) and 0<=locus<len(G) and old!=locus):raise ValueError('bad placement')
    alphabet=controls(G[old],G[locus],bits)
    start=(0,0,0,0)
    seen={start}
    q=deque([(start,[],[])])
    while q:
        (x,y,u,v),prefix,log=q.popleft()
        for w,a,b in alphabet:
            st=(table[x][a],(y,1,0)[b],(u,1,0)[a],table[v][b])
            r,s,t,h=st
            actual,alternate=lamp[r]+s,t+lamp[h]
            if actual!=alternate:
                return dict(to=locus,word=prefix+[w],local_predictions=log+[[actual,alternate]],states=len(seen))
            if st not in seen:
                seen.add(st)
                q.append((st,prefix+[w],log+[[actual,alternate]]))
    return None

def challenge(model,bits=16):
    if model[1]<0:return []
    out=[move(model,j,bits) for j in range(len(model[0])) if j!=model[1]]
    return sorted((p for p in out if p),key=lambda p:(len(p['word']),p['word'],p['to']))
