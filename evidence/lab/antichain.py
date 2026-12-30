"""A monotone version space represented by its lower and upper frontiers.
No route grammar, object IDs or adjacency input. One label per bit mask.
"""
import numpy as np
from .graph import Program,check
from itertools import combinations
import json

ALL=np.arange(256)
BITS=np.array([n.bit_count() for n in range(256)])
SUB=(ALL[:,None]&ALL)==ALL[:,None]
# SUB[a,b] means a is contained in b.
DOWN=SUB.T.copy()
UP=SUB.copy()

def render(clauses):
    return UP[list(clauses)].any(0)

class Bounds:
    def __init__(self,base=()):
        self.base=tuple(base)
        self.lo=render(base)
        self.hi=np.ones(256,dtype=bool)
        self.rows=[]
        self.cost=0

    def observe(self,j,b):
        check(j not in dict(self.rows))
        self.rows.append((j,b))
        if b:self.lo|=UP[j]
        else:self.hi&=~DOWN[j]
        self.cost+=256
        if np.any(self.lo&~self.hi):
            # The old program has been falsified. Revoke all inherited
            # assumptions. The recipient measurements are still valid.
            check(len(self.base)>0)
            self.base=()
            self.lo=render([i for i,y in self.rows if y])
            self.cost+=len(self.rows)*256
            check(not np.any(self.lo&~self.hi))

    def front(self):
        # Which extra closure would each possible answer force?
        unknown=self.hi&~self.lo
        i=np.flatnonzero(unknown)
        self.cost+=len(i)**2
        z=SUB[np.ix_(i,i)]
        return i,z.sum(0),z.sum(1)

    def probe(self,mode):
        ids,a,b=self.front()
        if not len(ids):return None
        if mode=='lower':k=np.argmax(a)
        elif mode=='balance':k=np.argmax(a*b)
        elif mode=='proof':
            # Favor an upper-bound challenge until a positive witness,
            # then isolate a minimal cause by testing deletions.
            targets=[j for j,t in self.rows if t and not any(i&j==i for i in self.base)]
            within=SUB[np.ix_(ids,targets)]
            if not within.any():k=np.argmax(a)
            else:
                smallest=sorted(targets,key=lambda j:(BITS[j],j))
                for x in smallest:
                    can=SUB[ids,x]
                    if can.any():
                        k=np.argmax(a*can)
                        break
        else:raise ValueError(mode)
        return int(ids[k])

    def exact(self):
        check(np.array_equal(self.lo,self.hi))
        return tuple(int(i) for i in np.flatnonzero(self.lo) if self.lo[DOWN[i]].sum()==1)

def practice(read):
    s=Bounds()
    while True:
        j=s.probe('proof')
        if j is None:break
        s.observe(j,read(j))
    return s.exact(),s.rows,s.cost

def consistent(base,rows):
    s=Bounds(base)
    inv=rows[0][1]
    for j,y in rows:s.observe(j,y^inv)
    return s

def induce(s,order=None):
    """Construct conjunctions by deleting literals until another deletion
    would make a paid negative fire. Prefer broad empirical coverage.
    """
    possible=np.flatnonzero(s.hi)
    cs=list(s.base)
    left=[j for j,y in s.rows if y and not render(cs)[j]]
    while left:
        fired=SUB[np.ix_(possible,left)]
        s.cost+=fired.size
        # Minimize literals, then cover as many observed positives as
        # possible. An arbitrary tie is resolved without any host labels.
        gain=fired.sum(1)
        k=int(np.argmax(np.where(gain,1000-40*BITS[possible]+gain,-1)))
        cs.append(int(possible[k]))
        left=[j for j in left if not UP[cs[-1],j]]
    return tuple(sorted(c for c in cs if all(c==x or c&x!=x for x in cs)))

def freeze(cs):
    check(len(set(cs))==len(cs) and all(1<=c<=255 for c in cs))
    return json.dumps(sorted(cs),separators=(',',':'))

def fit(raw,rows):
    result=render(json.loads(raw))
    values=[[0,0],[0,0]]
    for j,y in rows:values[int(result[j])][y]+=1
    return [int(b>a) for a,b in values]

def emit(raw,head,cut=()):
    # Detach exactly one wire between a generated AND term and the OR.
    # Every gate is made of ordinary D01 data operations.
    cs=json.loads(raw)
    ops=[['input'],['constant',0],['constant',1]]
    def node(*a):
        ops.append(list(a))
        return len(ops)-1
    x=[node('gather',0,((ALL>>i)&1).tolist()) for i in range(8)]
    out=1
    for c in cs:
        term=2
        for i in range(8):
            if c>>i&1:term=node('select',node('compare',x[i],2),term,1)
        ok=node('compare',term,2)
        out=node('select',ok,1 if c in cut else 2,out) if c not in cut else node('select',ok,out,out)
    return Program(dict(initial=[],nodes=ops,out=node('gather',out,head)))
