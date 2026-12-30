"""Factorized execution and active selection. No evaluator import."""
from functools import lru_cache
from itertools import combinations
from random import Random
import numpy as np
from .slots import emit,digest,advance,check

def layouts(p=(0,)):
    if len(p)==8:
        yield p
    else:
        for x in range(max(p)+2):
            yield from layouts(p+(x,))

SOLO=tuple(range(8))
CANDIDATES=tuple((p,a) for p in layouts() for a in range(1+(p!=SOLO)))
BASE=CANDIDATES.index((SOLO,0))
M=np.array([p for p,a in CANDIDATES])
A=np.array([a for p,a in CANDIDATES])
# The final bit sees only events routed to the same resource as the last
# request. Collapse the rest before executing a candidate. Exact under
# independent cells, no instructions that inspect other banks.
INDEX=np.array([((M==M[:,j,None])@(1<<np.arange(8)))+256*A for j in range(8)])

def local(law,w):
    state=(-1,)*len(law[0])
    for x in w:
        state,y=advance(law,state,x)
    return y

def known(w):
    stack=[]
    for x in w:
        hit=x in stack
        if hit:stack.remove(x)
        stack.insert(0,x)
        del stack[3:]
    return int(hit)

def table(words,law):
    fn=known if law is None else lambda w:local(law,w)
    bit=np.zeros((len(words),512),dtype=np.int8)
    count=0
    for i,w in enumerate(words):
        last=w[-1]//64
        channels=sorted({x//64 for x in w}-{last})
        # Evaluate once per relevant submask, reuse on all other partitions.
        mask=np.arange(256)
        used=(1<<last)+sum(1<<c for c in channels)
        ix=(mask&used)|(1<<last)
        vals=np.zeros(512,dtype=np.int8)
        for b in np.unique(ix):
            v=tuple(x for x in w if (1<<(x//64))&int(b))
            vals[b]=fn(v)
            vals[b+256]=fn(tuple(x%64 for x in v))
            count+=2*len(v)
        bit[i,:256]=vals[ix]
        bit[i,256:]=vals[256+ix]
    return bit,count

def matrix(words,law):
    b,steps=table(words,law)
    return np.stack([row[INDEX[w[-1]//64]] for row,w in zip(b,words)]),steps

@lru_cache(maxsize=1)
def offers():
    initial=((0,0),(0,1),(0,1,2,0),(0,1,2,3,0),(1,2,3,2,1),(2,1,2,3,4,2),(1,3,0,1,3,4,0),(1,2,3,1,2,4,1))
    extra=[]
    for i,j in combinations(range(8),2):
        x,y=64*i,64*j
        extra.extend([(x,y),(x,y+1,y+2,y+3,x)])
    rng=Random(872)
    # Multiple-client experiments include non-pairwise effects.
    for _ in range(384):
        x=64*rng.randrange(8)
        w=[x]+[64*rng.randrange(8)+rng.randrange(6) for _ in range(rng.randint(1,8))]
        w.append(x if rng.randrange(2) else 64*rng.randrange(8))
        extra.append(tuple(w))
    return tuple(dict.fromkeys(initial+tuple(extra)))

def pick(V,ids):
    # Medoid in the observable response space. Identity tie breaking
    # prefers leaving each port alone then the simplest changed candidate.
    check(len(ids)>0)
    if len(ids)==1:return int(ids[0])
    v=V[:,ids]
    support=2*v.sum(1)-len(ids)
    score=support@v
    good=ids[score==score.max()]
    return BASE if BASE in good else int(good[0])

def rebuild(V,paid):
    y=np.array([y for i,y in paid])
    idx=[i for i,y in paid]
    a=V[idx]
    return np.flatnonzero(((a^a[:1])==(y^y[0])[:,None]).all(0))

def acquire(V,ask,cap=32,choice=None):
    ids=np.arange(V.shape[1])
    words=offers()
    hist=[]
    logs=[]
    allowed=np.ones(len(V),bool)
    states={}
    cost=0
    for n in range(cap):
        votes=V[:,ids].sum(1)
        if n>=1 and not hist[0][1]:
            votes=len(ids)-votes
        split=np.minimum(votes,len(ids)-votes)
        if n<8:
            i=n
        elif choice is None:
            i=int(np.argmax(np.where(allowed,split,-1)))
        else:
            i=choice(ids,allowed,split,n)
        check(bool(allowed[i]) and len(words[i])<=10)
        incumbent=pick(V,ids)
        entry=dict(i=i,word=words[i],records=len(hist),remaining=cap-n,
                   ids=digest(ids.tolist()),live=len(ids),yes=int(votes[i]) if n else None,
                   program=incumbent,forecast=int(V[i,incumbent]^(1-hist[0][1])) if n else None,
                   split=int(split[i]),maximum=int(split[allowed].max()))
        entry['commit']=digest([entry,hist])
        y=ask(words[i])
        check(y in (0,1))
        cost+=1+len(words[i])
        logs.append(dict(entry,y=y))
        hist.append((i,y))
        allowed[i]=False
        ids=ids[(V[i,ids]^(1-hist[0][1]))==y]
        check(len(ids)>0)
        if n+1 in (8,16,24,32):
            states[n+1]=dict(index=pick(V,ids),cost=cost,remaining=len(ids))
    return states,logs,hist

def artifact(index,law):
    p,a=CANDIDATES[index]
    return emit(law,p,a)
