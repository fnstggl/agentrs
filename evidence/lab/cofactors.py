"""Factor an inferred local response into a tree, if possible.
An untaught gate is just its binary response vector, including reversals.
"""
from itertools import combinations
from functools import lru_cache
from collections import Counter
import numpy as np
from .record_search import N,D,check,Program,functions,predict,forecast

def split(t,k,i,j):
    # Compute the residual function of all untouched columns under the
    # four assignments to this pair. Compress iff only two residuals remain.
    rest=[h for h in range(k) if h not in (i,j)]
    offsets=[sum((x>>h&1)<<a for h,a in enumerate(rest)) for x in range(1<<(k-2))]
    u=[sum((t>>(v+(a<<i)+(b<<j))&1)<<h for h,v in enumerate(offsets)) for b in range(2) for a in range(2)]
    labels=sorted(set(u))
    if len(labels)!=2:return None
    gate=sum(labels.index(a)<<l for l,a in enumerate(u))
    if gate not in functions(2):return None
    residual=sum((a>>h&1)<<(h*2+s) for s,a in enumerate(labels) for h in range(len(offsets)))
    return gate,residual,rest

@lru_cache(None)
def factor(t,k=4):
    # Generalize the 3-input cofactor test recursively.
    if k==2:
        return () if t not in functions(2) else (((0,1,t),),)
    out=[]
    for i,j in combinations(range(k),2):
        part=split(t,k,i,j)
        if part:
            g,r,rest=part
            ids=[k]+rest+list(range(k+1,2*k))
            # Either naming of the intermediate bit computes the same function.
            rev=sum(((r>>(n^1))&1)<<n for n in range(1<<(k-1)))
            for gate,small in ((g,r),(15-g,rev)):
                out.extend(((i,j,gate),)+tuple((ids[a],ids[b],h) for a,b,h in ops) for ops in factor(small,k-1))
    return tuple(out)

def evaluate(ops,x):
    h=[x>>j&1 for j in range(4)]
    for i,j,g in ops:h.append(g>>(h[i]+2*h[j])&1)
    return h[-1]

def closure(ops=None):
    if ops is None:ops=functions(2)
    # Independent bottom-up enumeration over disjoint input sets.
    @lru_cache(None)
    def close(S):
        if len(S)==1:return {sum((j>>S[0]&1)<<j for j in range(16))}
        out=set()
        for k in range(1,len(S)):
            for L in combinations(S,k):
                if S[0] not in L:continue
                R=tuple(i for i in S if i not in L)
                for a in close(L):
                    for b in close(R):
                        cells=(~a&~b,a&~b,~a&b,a&b)
                        for op in ops:
                            out.add(sum(c for i,c in enumerate(cells) if (op>>i)&1)&65535)
        return out
    return sorted(close(tuple(range(4))))

def grammar():
    vocabulary=closure()
    for t in vocabulary:
        rules=factor(t)
        check(rules and all(sum(evaluate(r,x)<<x for x in range(16))==t for r in rules))
    return vocabulary

def preferred(table,ops):
    return min(factor(table),key=lambda row:(len({g for _,_,g in row}-set(ops)),sum(g not in ops for _,_,g in row)))

def compile_vm(m,cut=False,prior=(),ops=()):
    g,a,b,c,d=m
    nodes=[['input']]
    def add(*args):
        nodes.append(list(args))
        return len(nodes)-1
    bits={}
    def col(i):
        if i not in bits:bits[i]=add('gather',0,[(x>>i)&1 for x in range(N)])
        return bits[i]
    zero=add('constant',0)
    severed=False
    def side(s,t):
        nonlocal severed
        if not s:return add('constant',t)
        h=list(map(col,s))
        for i,j,v in preferred(t,ops):
            # One operand only. Give precedence to a newly inferred
            # non-monotone response over an ordinary binary node.
            left=h[i]
            if cut and not severed and v not in prior:
                left=zero
                severed=True
            h.append(add('gather',add('combine',left,add('affine',h[j],2,0)),[v>>r&1 for r in range(4)]))
        return h[-1]
    low,high=side(a,b),side(c,d)
    condition=add('compare',col(g),add('constant',1))
    never=add('compare',col(g),add('constant',2))
    out=add('select',never if cut and not severed else condition,high,low)
    return Program(dict(initial=[],nodes=nodes,out=out)).dump()

def projected(X,g):
    # Four independent positions. Store a packed base-32 signature for
    # each assignment of a subproblem. Never mix across batch boundaries.
    S=list(combinations([i for i in range(12) if i!=g],4))
    v=np.array(S)
    x=X.ravel()
    cells=sum(((x>>a[:,None])&1)<<i for i,a in enumerate(v.T))
    bins=(np.arange(len(S))[:,None]*2+((x>>g)&1))*16+cells
    # Integer accumulation, 12 batches * 5 bits. No float conversion.
    z=np.zeros(len(S)*32,dtype=np.int64)
    weights=np.repeat(1<<(5*np.arange(len(X))),31)
    np.add.at(z,bins.ravel(),np.tile(weights,len(S)))
    check(np.all(z.reshape(len(S),32).sum(1)==(1<<(5*len(X)))-1))
    return S,z.reshape(len(S),2,16)

def enumerate_programs(X,Y,codes,work):
    X=np.asarray(X)
    Y=np.asarray(Y)
    check(X.ndim==2 and X.shape[1]==31 and len(X)==len(Y) and len(X)>=8)
    check(X.min()>=0 and X.max()<N and Y.min()>=0 and Y.max()<=31)
    n=min(len(X),12)
    target=int((1<<(5*np.arange(n)))@Y[:n])
    C=len(codes)
    out=[]
    # Sum the bit counts using a 2 x 8-bit lookup for each candidate table.
    W=((np.arange(256)[:,None]>>np.arange(8))&1).T.copy()
    lo=np.array(codes)&255
    hi=np.array(codes)>>8
    for g in range(12):
        S,z=projected(X[:n],g)
        p,q=z[:,:,:8]@W,z[:,:,8:]@W
        A=(p[:,0,lo]+q[:,0,hi]).ravel()
        B=target-(p[:,1,lo]+q[:,1,hi]).ravel()
        order=np.argsort(A)
        keys=A[order]
        # Sort both sides before searching.
        rev=np.argsort(B)
        where=np.searchsorted(keys,B[rev])
        valid=np.flatnonzero((where<len(keys))&(keys[where.clip(max=len(keys)-1)]==B[rev]))
        work['branch_signatures']+=len(A)*2
        work['pairs']+=len(A)**2
        work['lookups']+=len(A)
        for i in valid:
            u=where[i]
            j=rev[i]
            l,k=divmod(j,C)
            while u<len(A) and keys[u]==B[j]:
                work['hits']+=1
                r,h=divmod(order[u],C)
                m=(g,S[r],codes[h],S[l],codes[k])
                if len(X)==n or np.array_equal(forecast(m,X[n:]),Y[n:]):out.append(m)
                u+=1
    work['kept']+=len(out)
    return sorted(out)
