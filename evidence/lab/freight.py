"""Learn to choose counterexamples to a reused projection, then emit an
ordered decision graph retaining exactly the unresolved distinctions."""
import json
from random import Random
import numpy as np
from .antichain import Bounds,UP,DOWN,SUB,BITS,ALL,check,render,Program

def transfer(seed):
    """Estimate size frequencies of new minimal positive causes. Practice
    is a family of Boolean predicates, with no link order or graph inputs.
    """
    rng=Random(seed)
    hist=np.ones(9)
    calls=work=0
    for _ in range(48):
        terms=[]
        for _ in range(rng.randint(1,4)):
            terms.append(sum(1<<j for j in rng.sample(range(8),rng.randint(2,6))))
        y=render(terms)
        s=Bounds()
        while True:
            j=s.probe('proof')
            if j is None:break
            s.observe(j,int(y[j]))
        calls+=len(s.rows)
        work+=s.cost
        for x in s.exact():hist[BITS[x]]+=1
    return hist/np.bincount(BITS),hist.tolist(),calls,work

def propose(s,prior,mode):
    # Validate the inherited clauses before hard-merging any of their
    # consequences. Failure releases the entire prior, including the
    # other clauses. Unlike a target-specific oracle this costs labels.
    for j in s.base:
        if not any(t and i&j==i for i,t in s.rows):
            return int(j),['check',0,1]
    i,a,b=s.front()
    if not len(i):return None,None
    if mode=='proof':return s.probe('proof'),['proof',0,1]
    if mode=='cover':return int(i[np.argmax(a)]),['cover',0,1]
    # Every observed positive outside the base must have at least one
    # minimal cause below it. Approximate its mass with the practice
    # histogram conditional on surviving all observed negatives.
    p0=np.ones(len(i))
    q=0
    for j,t in s.rows:
        if not t or any(c&j==c for c in s.base):continue
        causes=np.flatnonzero(s.hi&DOWN[j])
        w=prior[BITS[causes]]
        p0*=1.-(w@SUB[np.ix_(causes,i)])/w.sum()
        s.cost+=len(causes)*len(i)
        q+=1
    if not q:
        causes=np.flatnonzero(s.hi&~s.lo)
        w=prior[BITS[causes]]
        p0=1.-(w@SUB[np.ix_(causes,i)])/w.sum()
        s.cost+=len(causes)*len(i)
    # One-step reduction of provably undecided messages. No look at
    # candidate answers. Both endpoints are feasible monotone functions.
    k=int(np.argmax(p0*a+(1.-p0)*b))
    return int(i[k]),['range',int(a[k]),int(b[k]),round(float(1-p0[k]),8)]

def classify(s):
    # The positive and negative extremes are each one output cell.
    # Each still undecided vector has its own address, even if no
    # minimal cause has yet proposed to distinguish it.
    free=np.flatnonzero(s.hi&~s.lo)
    state=s.lo.astype(int)
    state[free]=np.arange(len(free))+2
    return state,free

def compile_body(states):
    """Generate a layered DAG by coalescing identical cofactors bottom up.
    Output state labels are canonicalized by first occurrence below.
    """
    check(len(states)==256)
    remap={}
    current=[remap.setdefault(int(v),len(remap)) for v in states]
    levels=[]
    for _ in range(8):
        table={}
        current=[table.setdefault(pair,len(table)) for pair in zip(current[::2],current[1::2])]
        levels.append([list(pair) for pair in table])
    check(current==[0])
    return json.dumps(levels[::-1],separators=(',',':'))

def address(raw):
    k=np.zeros(256,dtype=int)
    for depth,table in enumerate(json.loads(raw)):
        k=np.array(table)[k,(ALL>>(7-depth))&1]
    return k

def fresh(raw,rows):
    """Fit terminal labels alone. Use only order constraints common to
    every raw input in a cell. Assign zero to a still-undecided cell.
    """
    ids=address(raw)
    inv=rows[0][1]
    positive=np.array([i for i,y in rows if y!=inv],int)
    forced=UP[positive].any(0)
    # Unknowns are singletons. Preserve the witnessed all-on class.
    head=np.ones(ids.max()+1,int)
    np.minimum.at(head,ids,forced.astype(int))
    totals=np.zeros((len(head),2),int)
    for i,y in rows:totals[ids[i],y^inv]+=1
    labeled=totals.sum(1)>0
    head[labeled]=(totals[labeled,1]>totals[labeled,0])
    return (head^inv).tolist()

def emit(raw,head):
    # A state ID and an observed bit address the outgoing edge pair.
    ops=[['input'],['constant',0]]
    def node(*a):
        ops.append(list(a))
        return len(ops)-1
    k=1
    for i,t in enumerate(json.loads(raw)):
        bit=node('gather',0,((ALL>>(7-i))&1).tolist())
        ix=node('combine',node('affine',k,2,0),bit)
        k=node('gather',ix,[j for row in t for j in row])
    return Program(dict(initial=[],nodes=ops,out=node('gather',k,head)))

def intervention(raw,j):
    # At a witnessed positive previously assigned to the blank class,
    # replace exactly its terminal edge by the edge to the blank address.
    # This can affect more than one raw input in a reduced DAG.
    t=json.loads(raw)
    k=0
    for depth,layer in enumerate(t[:-1]):k=layer[k][(j>>(7-depth))&1]
    row=t[-1][k]
    saved=row[j&1]
    check(saved!=0)
    row[j&1]=0
    cut=json.dumps(t,separators=(',',':'))
    row[j&1]=saved
    check(json.dumps(t,separators=(',',':'))==raw)
    return cut,[k,j&1,saved]
