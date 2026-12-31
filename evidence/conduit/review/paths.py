"""Evaluator-only equality and shortest structural separators on released wirings.

p[6*i+2*j+d] is the bit assigned to j -> (j+d)%3 at layer i.
All functions below take displays normalized by the silent reading.
"""
from itertools import product

NATURAL=tuple(range(30))
FULL=(1<<30)-1
LAWS=('Through','Staged')


def check(ok,why):
    if not ok:
        raise ValueError(why)


def edge(i,j,d):
    return 6*i+2*(j%3)+d


def decode(n):
    i,s=divmod(n,6)
    return i,s//2,s%2


def route_paths():
    for source,steps in product(range(3),product(range(2),repeat=5)):
        j=source
        walk=[]
        for i,d in enumerate(steps):
            walk.append(edge(i,j,d))
            j=(j+d)%3
        yield tuple(walk)


ROUTES=tuple(route_paths())


def legal(kind,p):
    check(kind in LAWS and all(type(e) is int for e in p) and
          sorted(p)==list(NATURAL),'timing or permutation')


def hop(tracks,mask):
    available=0
    for j in range(3):
        if tracks>>j&1:
            if mask>>(2*j)&1:
                available|=1<<j
            if mask>>(2*j+1)&1:
                available|=1<<((j+1)%3)
    return available


def replay(kind,p,word):
    legal(kind,p)
    prev=0
    out=[]
    for mask in word:
        check(type(mask) is int and 0<=mask<=FULL,'invalid setting')
        gates=sum((mask>>e&1)<<j for j,e in enumerate(p))
        current=hop(hop(7,gates),gates>>6)
        tracks=prev if kind=='Staged' else current
        for shift in (12,18,24):
            tracks=hop(tracks,gates>>shift)
        out.append(int(bool(tracks)))
        prev=current
    return out


def split(kind,p,indices):
    a=b=0
    for i in indices:
        if i<12 and kind=='Staged':
            a|=1<<p[i]
        else:
            b|=1<<p[i]
    return a,b


def footprint(kind,p):
    legal(kind,p)
    return frozenset(split(kind,p,walk) for walk in ROUTES)


def cuts():
    """The 38 minimal shut sets of size six in physical edge coordinates."""
    for boundaries in product(range(8),repeat=4):
        left=7
        shut=[]
        for i,right in enumerate((*boundaries,0)):
            for j,d in product(range(3),range(2)):
                if left>>j&1 and not right>>((j+d)%3)&1:
                    shut.append(edge(i,j,d))
            left=right
        if len(shut)==6:
            yield tuple(shut)


CUTS=tuple(sorted(set(cuts())))


def separator(kind,p,other,q):
    """None iff equal. Otherwise return shortest witness and a forcing cube.

    Append zeros on the right for a full order. Equal timing admits a
    directional witness wherever either function is 1 and the other 0.
    """
    src=footprint(kind,p)
    tgt=footprint(other,q)
    if src==tgt:
        return None
    reverse=kind=='Staged' and other=='Through'
    if reverse:
        return separator(other,q,kind,p)
    path=min(src-tgt)
    closed=next(split(other,q,c) for c in CUTS if
                not any(x&y for x,y in zip(path,split(other,q,c))))
    word=list(path) if kind=='Staged' else [path[1]]
    check(replay(kind,p,word)[-1]==1 and replay(other,q,word)[-1]==0,'positive witness')
    check(replay(other,q,[FULL^z for z in closed])[-1]==0,'negative certificate')
    return dict(word=word,on=list(path),off=list(closed),positive=kind)


def class_order():
    """One legal eight-frame classifier following the two mandatory anchors."""
    word=[FULL]
    for t in range(5):
        closed=(15<<(8+4*t))|((1<<(28+t//2)) if t<4 else 0)
        word.append(FULL^closed)
    for bit in range(2):
        word.append(sum(1<<j for j in range(8,30) if (j>>bit)&1))
    return word
