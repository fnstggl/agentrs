"""Is the source's actual computation doing work? Frozen-transcript intervention."""
import json,sys
import numpy as np
from itertools import permutations
from .host import episode,permutation
from .reuse import Archive,score,trust
from .transfer import ast
from .program import value,rebind,leaves
from .discovery import cube

def mutants(t):
    if type(t) is int:return
    if len(t)==3:
        for op in ('&','|','^'):
            if t[0]!=op:yield (op,t[1],t[2])
    for i in range(1,len(t)):
        for u in mutants(t[i]): yield t[:i]+(u,)+t[i+1:]

def incompatible(t):
    # Replace a primitive only if the resulting function is outside the
    # entire donor orbit under every reassignment and both output codes.
    ports=sorted(set(leaves(t)))
    X=cube(len(ports))
    orbit=set()
    for perm in permutations(range(len(ports))):
        v=value(rebind(t,dict(zip(ports,perm))),X)
        orbit.update((v.tobytes(),(1-v).tobytes()))
    for candidate in mutants(t):
        v=value(rebind(candidate,{x:i for i,x in enumerate(ports)}),X)
        if v.tobytes() not in orbit:
            return candidate
    return None

def run(a,t,model):
    X,Y,_=episode(a['target'],a['seed'],recipient='fresh')
    ix,y=a['ids'],a['y']
    base=ast(a['trees']['fresh'])
    def choose(tree):
        arc=Archive(tree,permutation(a['seed']))
        for i,b in zip(ix,y):arc.hear(X[i],b)
        ans,_,F=arc.result(X,ix,y,base)
        return ans if model(F[None,:])[0]>0 else base
    wrong=incompatible(t)
    intact=choose(t)
    if intact!=ast(a['trees']['learned']):raise ValueError('selection replay')
    trees=dict(intact=intact,wrong=choose(t if wrong is None else wrong),
               restored=choose(ast(json.loads(json.dumps(t)))),none=base)
    scores=score(X,Y,ix,y,trees)
    if scores['intact']!=a['scores']['learned']:raise ValueError('no replay')
    return dict(seed=a['seed'],kind=a['source'],donor_cap=a['donor_cap'],n=len(ix),wrong=wrong,trees=trees,scores=scores)

if __name__=='__main__':
    model=trust()[0]
    for r,q in zip(map(json.loads,open(sys.argv[1])),map(json.loads,open(sys.argv[2])),strict=True):
        if r['source']==r['target'] and r['active']:
            for a in (r,q):print(json.dumps(run(a,ast(r['donor']),model)))
