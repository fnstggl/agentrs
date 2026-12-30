"""Lift a circuit through successively finer equivalence classes of its inputs.
A leaf represents a whole column class. Separate occurrences split independently.
Only equality on inputs permits merging. Equal predictions never merge factors.
"""
from itertools import combinations_with_replacement,product
import numpy as np
from .graph import Program,check

def learn(call):
    a=np.array([[[call(i,j,k) for k in range(11)] for j in range(11)] for i in range(3)])
    check(np.array_equal(a,a.transpose(0,2,1)))
    return a

def classes(X):
    b={}
    for i,col in enumerate(zip(*X)):
        b.setdefault(col,[]).append(i)
    return list(b.values())

def trees(u,n=3):
    # Acyclic terms up to n binary nodes, children commute by calibration.
    gen=[list(u)]
    for k in range(1,n+1):
        here=[]
        for i in range((k-1)//2+1):
            j=k-1-i
            pairs=combinations_with_replacement(gen[i],2) if i==j else product(gen[i],gen[j])
            for a,b in pairs:
                here.extend((g,a,b) for g in range(3))
        gen.append(here)
    return [t for v in gen for t in v]

def leaves(t):
    return [t] if type(t)==int else leaves(t[1])+leaves(t[2])

def expand(t,choices):
    if type(t)==int:
        yield from choices[t]
    else:
        for a in expand(t[1],choices):
            for b in expand(t[2],choices):
                yield (t[0],a,b)

def eval1(t,x,T):
    if type(t)==int:return x[t]
    g,a,b=t
    return int(T[g,eval1(a,x,T),eval1(b,x,T)])

def prune(B,X,Y,T,bill):
    for x,y in zip(X,Y):
        bill[0]+=len(B)
        B=[(t,r) for t,r in B if eval1(t,x,T)==(10-y if r else y)]
        if not B:break
    return B

def initial(X,Y,T,bill,depth=3):
    terms=trees([v[0] for v in classes(X)],depth)
    return prune([(t,r) for t in terms for r in (False,True)],X,Y,T,bill)

def refine(B,old,new):
    reps={j:v[0] for v in new for j in v}
    d={v[0]:sorted(set(reps[j] for j in v)) for v in old}
    return [(u,r) for t,r in B for u in expand(t,d)]

def predict(B,x,T):
    return [10-y if r else y for t,r in B for y in [eval1(t,x,T)]]

def compress(B):
    return len(set(t for t,r in B))

def inspect(B,X,offers,T,bill):
    C=classes(X)
    # Distinguish descendants, including assignments agreeing on every paid row.
    # The offers are unlabeled. No ability to inspect their outcomes.
    V=refine(B,C,classes(X+offers))
    def forecast(x):
        h=np.bincount(predict(V,x,T),minlength=11)
        bill[1]+=len(V)
        return h.tolist()
    return [forecast(x) for x in offers]

def fit(t,T,X,Y):
    v=[eval1(t,x,T) for x in X]
    return sum(1 if a==b else 0 for a,b in zip(v,Y))<sum(1 if 10-a==b else 0 for a,b in zip(v,Y))

def choose(B,donor):
    if not B or any(t==donor for t,r in B):return donor
    return min((t for t,r in B),key=lambda t:(len(leaves(t)),repr(t)))

def collect(T,donor,first,pool,tail,ask,schedule=None,depth=3):
    X=first.copy()
    Y=list(map(ask,X))
    bill=[0,0]
    B=initial(X,Y,T,bill,depth)
    log=[]
    for level,n in enumerate((2,2,4)):
        avail=pool[level].copy()
        for _ in range(n):
            # While earlier groups are split, each query retains the full
            # distribution over both child bindings of every extant term.
            H=inspect(B,X,avail,T,bill) if B else [[0]*11 for x in avail]
            if schedule is None:
                idx=min(range(len(avail)),key=lambda i:sum(z*z for z in H[i]))
            else:
                idx=schedule[len(log)]%len(avail)
            x=avail.pop(idx)
            V=refine(B,classes(X),classes(X+[x]))
            pred=predict(V,x,T)
            bill[1]+=len(V)
            log.append([idx,len(B),len(V),np.bincount(pred,minlength=11).tolist()])
            X.append(x)
            Y.append(ask(x))
            B=prune(V,[x],Y[-1:],T,bill)
    t=choose(B,donor)
    return t,B,X+tail,Y+list(map(ask,tail)),log,bill

def compile_graph(t,T,cut=False):
    # No knowledge of table semantics. Store only actually used channels.
    use=sorted(set(leaves(t)))
    nodes=[]
    def emit(*args):
        nodes.append(list(args))
        return len(nodes)-1
    x=emit('input')
    i=emit('read',0)
    emit('write',0,emit('affine',i,1,1))
    val={}
    for j,a in enumerate(use,1):
        old=emit('read',j)
        val[a]=old
        on=emit('compare',i,emit('constant',a))
        emit('write',j,emit('select',on,x,old))
    def build(z):
        if type(z)==int:return val[z]
        g,a,b=z
        L=build(a)
        R=emit('constant',0) if cut and z==t else build(b)
        return emit('gather',emit('combine',emit('affine',L,11,0),R),T[g].ravel().tolist())
    out=build(t)
    return Program(dict(initial=[0]*(len(use)+1),nodes=nodes,out=out)).dump()
