"""Recover ordered choices from permutation experiments and two modular counts."""
from itertools import combinations
from collections import defaultdict
import numpy as np
from itinerary import port
from . import search
from .compile import emit
from .records import read,archive,canonical,digest,measure,total,require
from .review.rival import _fresh_choice

EDGES=list(combinations(range(6),2))


def primary(x,z):
    # The 16 coordinates refer to two runs on each of eight pages.
    pages=x[3:11,1,1:].reshape(8,6,4).repeat(2,axis=0)
    require((np.sort(pages,axis=2)==np.arange(4)).all() and
            (pages!=np.arange(4)).all(),'derangements')
    roots=np.tile([0,1],8)
    def walk(table,state,left,word):
        if left==0:
            yield state.astype('u1').tobytes(),word
            return
        for j in range(6):
            yield from walk(table,table[np.arange(16),j,state],left-1,word+(j,))
    left=defaultdict(list)
    for key,w in walk(pages,roots,4,()):
        left[key].append(w)
    return sorted(a+b[::-1] for key,b in walk(pages.argsort(2),z[3:11].ravel(),5,())
                  for a in left.get(key,()))


def histograms(z):
    # A missing measurement imposes no constraint. Repeated ones intersect.
    counts=[list(range(10)) for _ in EDGES]
    for j,(l,r) in enumerate(z[11:19].tolist()):
        second=(r-1)%4
        first=(l-second)%4
        if first==1:
            return []
        for i,m,t in ((2*j,3,[0,2,3].index(first)),((2*j+1)%15,4,second)):
            counts[i]=[a for a in counts[i] if (9-a-t)%m==0]
    if not all(counts):
        return []
    least=[sum(v[0] for v in counts[j:]) for j in range(16)]
    def all_counts(i,left,used):
        if i==15:
            if not left:
                yield used
            return
        for a in counts[i]:
            if a+least[i+1]>left:
                break
            yield from all_counts(i+1,left-a,used+[a])
    return list(all_counts(0,9,[]))


def assignments(p,h,work):
    # Consume one unordered edge incident to the current primary at each step.
    def visit(i,steps):
        work['nodes']+=1
        if i==9:
            yield steps
            return
        a=p[i]
        for j,(u,v) in enumerate(EDGES):
            if h[j] and a in (u,v):
                b=v if a==u else u
                h[j]-=1
                yield from visit(i+1,steps+[5*a+b-int(b>a)])
                h[j]+=1
    yield from visit(0,[])


def solve(pages,answers):
    port.check(pages,answers)
    x=np.array(pages,'u1')
    y=np.array(answers,'u1')
    c=answers[0][0]
    z=(y.astype(int)-c)%4
    if z[2].tolist()==[0,1]:
        return search.solve(pages,answers,'one')
    require(z[2].tolist()==[2,2] and len(x) in (16,32),'pulse')
    prim=primary(x,z)
    hist=histograms(z)
    log=dict(offset=c,primaries=prim,histograms=len(hist),nodes=0,left=6**4,right=6**5)
    w=sorted([[0]+v for p in prim for h in hist for v in assignments(p,h,log)])
    bank=[]
    if w:
        votes=search.score(x,y,w)
        bank=[[0,v[1:]] for i,v in enumerate(w) if votes[i,c]==2*len(y)]
    log.update(tested=len(w),count=len(bank),support=digest(canonical(bank)),offered=bank[:256])
    if not bank:
        answer,log['fallback']=search.solve(pages,answers,'climb')
        return answer,log
    j,detail=_fresh_choice(bank[:256])
    log.update(selected=j,choice=detail)
    return bank[j],log


def unit(t):
    arms={}
    for n,name in ((16,'specialist'),(32,'specialist-cold')):
        x,y=t['x'][:n],t['y'][:n]
        (s,log),c=measure(solve,x,y)
        v,e=measure(emit,s)
        arms[name]=dict(v,cost=total(c,e),work=log,prefix=digest(canonical([x,y])))
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


if __name__=='__main__':
    t=read('buy-isolate')
    archive('conditional-isolate',lambda g,k:unit(t[g,k]))
