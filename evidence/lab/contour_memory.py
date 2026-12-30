"""Salvage common semantics from rejected graphs. Keep slot uncertainty.
Never rewrite an already deployed graph. No grader dependency.
"""
from itertools import combinations
import numpy as np
from .fold import initial,refine,prune,classes,check
from .fold import leaves,eval1
from .contour import consolidate

def admit(candidates,T,X,Y):
    # Use all logged evidence before discarding an entire operation.
    # A deployable body remains immutable. Return a separate memory entry.
    # Accept a response surface only if every survivor is symmetric,
    # has exactly two distinct bindings in its syntax and gives the same map.
    alive=[]
    for t,rev in candidates:
        if all(eval1(t,x,T)==(10-y if rev else y) for x,y in zip(X,Y)):
            alive.append((t,rev))
    surfaces={}
    for t,rev in alive:
        if len(set(leaves(t)))!=2:return None,alive
        table=consolidate(t,T)
        if table is None:return None,alive
        if rev:table=10-table
        surfaces[table.tobytes()]=table
    return (next(iter(surfaces.values())) if len(surfaces)==1 else None),alive

def recover(A,X,Y):
    check(len(X)==len(Y) and 8<=len(X)<=32 and all(len(x)==64 for x in X))
    bill=[0,0]
    tables={}
    details=[]
    ambiguous=False
    for ids in combinations(range(len(A)),3):
        T=A[list(ids)]
        B=initial(X[:8],Y[:8],T,bill)
        for j in range(8,len(X)):
            B=prune(refine(B,classes(X[:j]),classes(X[:j+1])),X[j:j+1],Y[j:j+1],T,bill)
            if not B:break
        # Two occurrences in the same column class need not be the
        # same variable. Test all bindings before making a memory entry.
        if not B:continue
        distinct=refine(B,classes(X),[[i] for i in range(64)])
        table,_=admit(distinct,T,[],[])
        details.append((ids,len(B),len(distinct),table is not None))
        if table is None:ambiguous=True
        else:tables[table.tobytes()]=table
    ok=not ambiguous and len(tables)==1
    return next(iter(tables.values())) if ok else None,details,bill[0]

def retain(old,proposed):
    if proposed is None or any(np.array_equal(proposed,h) for h in old):
        return old
    return np.concatenate((old,proposed[None]))

class OperationMemory:
    """Apply to a paid practice session, independently of the recipient head.
    No task labels, bindings or future queries allowed at the memory interface.
    """
    def __init__(self,base):
        self.A=np.asarray(base,dtype=int).copy()
        self.log=[]

    def update(self,X,Y):
        # Caller supplies only observed rows. The action is admission or abstention.
        before=len(self.A)
        surface,proof,attempts=recover(self.A,X,Y)
        self.A=retain(self.A,surface)
        self.log.append(dict(labels=len(Y),before=before,after=len(self.A),
                             support=proof,search=attempts))
        return len(self.A)>before

    def editor(self):
        from .contour import catalog
        T=self.A[3:]
        if len(T)<2:return T,[]
        return T,catalog(T)[0]
