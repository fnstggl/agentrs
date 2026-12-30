"""Learn factorizations by anti-unifying actual winning arithmetic programs."""
from itertools import combinations,product
import numpy as np
import json

OPS=('plus','gap','min','max')
def op(k,x,y):
    if k=='plus':return x+y
    if k=='gap':return abs(x-y)
    if k=='min':return np.minimum(x,y)
    if k=='max':return np.maximum(x,y)
    raise ValueError(k)

def trees(fields):
    if len(fields)==1:
        yield fields[0]
        return
    for size in range(1,len(fields)):
        for side in combinations(fields[1:],size-1):
            left=(fields[0],)+side
            right=tuple(j for j in fields if j not in left)
            for a,b,k in product(trees(left),trees(right),OPS):
                yield k,a,b

def square_each(t):
    if type(t) is int:return
    k,a,b=t
    yield ('square',t)
    for s in square_each(a):yield k,s,b
    for s in square_each(b):yield k,a,s

def evaluate(t,x):
    if type(t) is int:return x[:,t]
    if t[0]=='square':return evaluate(t[1],x)**2
    return op(t[0],evaluate(t[1],x),evaluate(t[2],x))

def match(x,y):
    answers=[]
    attempts=0
    for p in trees((0,1,2,3)):
        for t in (p,*square_each(p)):
            attempts+=1
            if np.array_equal(evaluate(t,x),y):answers.append(t)
    assert attempts==3840
    return answers,attempts

def flatten(t):
    if type(t) is int:return [t]
    return sum([flatten(a) for a in t[1:]],[])

def holes(t):
    if type(t) is int:return '_'
    return (t[0],*(holes(a) for a in t[1:]))

def factor(t):
    # Demand the same local subprogram after renaming. The two groups
    # must be contiguous disjoint copies, never supplied by the caller.
    sq=t[0]=='square'
    k,a,b=t[1] if sq else t
    if holes(a)!=holes(b):return None
    if sorted(flatten(a))!=[0,1] or sorted(flatten(b))!=[2,3]:return None
    return (a[0],k,sq)

def associative(k):
    a,b,c=np.indices((9,9,9))
    return np.array_equal(op(k,op(k,a,b),c),op(k,a,op(k,b,c)))

def discover(samples):
    report=[]
    for x,y in samples:
        candidates,work=match(x,y)
        factors={factor(t) for t in candidates}
        accepted=len(factors)==1 and None not in factors
        report.append(dict(trials=work,matches=candidates,
                           factor=factors.pop() if accepted else None))
    return report

def invent(report,remove=None):
    pieces=[tuple(r['factor']) for i,r in enumerate(report)
            if r['factor'] is not None and i!=remove]
    maps=sorted(set(m for m,_,_ in pieces))
    folds=sorted(set(k for _,k,_ in pieces if associative(k)))
    powers=sorted(set(s for _,_,s in pieces))
    return list(product(maps,folds,powers))

if __name__=='__main__':
    from lessons import donors
    d=discover(donors())
    print(json.dumps(dict(lessons=d,synthesized=invent(d)),indent=2))
