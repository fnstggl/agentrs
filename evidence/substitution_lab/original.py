"""Black-box learning of a recurrent representation. No task imports."""
from itertools import product
from collections import deque,Counter
from time import process_time_ns as clock
import numpy as np

def induce(n,ask,cap=8192):
    cache={}
    def query(w):
        if w not in cache:
            if len(cache)>=cap:raise ValueError('practice budget')
            y=tuple(ask(w))
            if len(y)!=len(w)+1 or any(i not in (0,1) for i in y):raise ValueError('reply')
            for i,b in enumerate(y):
                if cache.setdefault(w[:i],b)!=b:raise ValueError('conflict')
            log.append((w,y))
        return cache[w]
    log=[]
    records=[]
    tests=[()]
    costs=Counter()
    start=clock()
    def signature(p):
        costs['projections']+=len(tests)
        return tuple(query(p+q) for q in tests)
    def trace(w,H,Y):
        i=0
        for x in w:i=H[i][x]
        return Y[i]
    while True:
        reps=[()]
        names={signature(()):0}
        H=[];Y=[]
        for p in reps:
            Y.append(query(p))
            row=[]
            for x in range(n):
                r=p+(x,)
                s=signature(r)
                if s not in names:
                    names[s]=len(reps)
                    reps.append(r)
                row.append(names[s])
            H.append(row)
        # Test whether the claimed equivalence survives a further action.
        # Also test short walks beyond the active boundary to avoid treating
        # an unobserved discrepancy as a proof of equivalence.
        violation=None
        for length in (1,2,3):
            for p in reps:
                for ext in product(range(n),repeat=length):
                    h=p+ext
                    j=0
                    for x in h:j=H[j][x]
                    for tail in tests:
                        if query(h+tail)!=trace(h+tail,H,Y):
                            violation=h+tail
                            break
                    if violation:break
                if violation:break
            if violation:break
        if not violation:break
        # Along the erroneous trajectory replace the actual history by
        # its representative. The predicted answer must change somewhere.
        i=0
        for j,a in enumerate(violation):
            nxt=H[i][a]
            future=violation[j+1:]
            lhs=reps[i]+(a,)
            rhs=reps[nxt]
            if query(lhs+future)!=query(rhs+future):
                assert signature(lhs)==signature(rhs) and future not in tests
                records.append(dict(states=len(H),left=lhs,right=rhs,test=future,
                                  before=signature(lhs),after=[query(lhs+future),query(rhs+future)]))
                tests.append(future)
                break
            i=nxt
        else:raise ValueError('missing counterexample')
    assert all(trace(w,H,Y)==y for w,y in cache.items())
    return dict(H=H,Y=Y,tests=tests,reps=reps,splits=records,log=log,
                bill=dict(costs,resets=len(log),actions=sum(len(w) for w,y in log),
                          readings=sum(len(y) for w,y in log),elapsed=clock()-start))

def compile_actions(model,depth=4):
    H=np.asarray(model['H'])
    n=H.shape[1]
    initial=tuple(range(len(H)))
    lookup={initial:initial}
    path={():initial}
    for d in range(1,depth+1):
        for w in product(range(n),repeat=d):
            h=tuple(int(j) for j in H[list(path[w[:-1]]),w[-1]])
            path[w]=lookup.setdefault(h,h)
    return path

def witness(a,b):
    seen={(0,0)}
    todo=deque([(0,0,())])
    while todo:
        i,j,p=todo.popleft()
        if a['Y'][i]!=b['Y'][j]:return p
        for x,(h,k) in enumerate(zip(a['H'][i],b['H'][j],strict=True)):
            if (h,k) not in seen:
                seen.add((h,k))
                todo.append((h,k,p+(x,)))
    return None

def erase(m):
    # Delete the final discriminator, redirecting states to the first
    # representative in the remaining partition. Keep alphabet and readout.
    def sig(i,q):
        for x in q:i=m['H'][i][x]
        return m['Y'][i]
    seen={}
    mapping=[seen.setdefault(tuple(sig(i,q) for q in m['tests'][:-1]),i) for i in range(len(m['H']))]
    return dict(H=[[mapping[j] for j in row] for row in m['H']],Y=m['Y'],mapping=mapping)
