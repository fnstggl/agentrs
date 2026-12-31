"""Local geometry and exact rule-identification limits on uniform reset words."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations,product
from math import comb,factorial,log2,ceil
from random import Random
import json

EVEN=tuple(i for i in range(128) if i.bit_count()%2==0)
PAIRS=tuple(i for i in EVEN if i.bit_count()==2)
TRIPLES=((0,1,2),(0,3,4),(1,3,5))


def drop(x,d):
    return (x&((1<<d)-1))|((x>>(d+1))<<d)


def simulate(word,d):
    # d=None is Anchor. The six other bits are always used.
    seq=[drop(x,6 if d is None else d) for x in word]
    r=p=seq[0]
    response=[0]
    for x in seq[1:]:
        join=(x^r).bit_count()<=2
        response.append(int(join))
        if not join:
            r=x
        elif d is not None:
            r=(r&p)|(r&x)|(p&x)
        p=x
    return tuple(response)


def tests():
    w=[]
    for a,c,f in TRIPLES:
        b=next(j for j in range(7) if j not in (a,c,f))
        base=0 if not w else w[-1]^63
        w.extend([base,base^(1<<a)^(1<<b),base^(1<<a)^(1<<c),base^(1<<c)^(1<<f)])
    signs=[simulate(w,d)[3::4] for d in (*range(7),None)]
    if len(set(signs))!=8:
        raise AssertionError('separation')
    return dict(word=w,signatures=signs)


def geometry():
    # Verify all lower-neighbor signatures and star propagation.
    for size in (4,6):
        layer=[x for x in EVEN if x.bit_count()==size]
        for x in layer:
            lower=[y for y in EVEN if (x^y).bit_count()==2 and y.bit_count()==size-2]
            if len(lower)!=comb(size,2) or any(y&x!=y for y in lower):
                raise AssertionError('lower sets')
    for x in EVEN:
        for y in EVEN:
            z=int((x^y).bit_count()<=2)
            for d in (None,*range(7)):
                if simulate([x,y,x,y,x],d)!=(0,z,z,z,z):
                    raise AssertionError('restore')
    signatures=[tuple(int((x^y).bit_count()<=2) for y in PAIRS) for x in EVEN]
    if len(set(signatures))!=58:
        raise AssertionError('common far signatures')
    return [len(EVEN),len(PAIRS),sum(x.bit_count()==4 for x in EVEN),
            sum(x.bit_count()==6 for x in EVEN)]


def common(k,anchor=False,n=32):
    # State = representative XOR previous actual swatch, per candidate.
    omitted=tuple(1<<j for j in range(k))
    start=(0,)*(k+anchor)
    todo=[start]
    ids={start:0}
    nxt=[]
    for r in todo:
        row=Counter()
        for v in EVEN:
            hit=(v^r[0]).bit_count()<=2
            if any(((v^m).bit_count()<=2)!=hit for m in r[1:]):
                continue
            s=start
            if hit:
                u=tuple(v&~m for m in r[:k])
                s=tuple(a^b if a.bit_count()&1 else a for a,b in zip(u,omitted))
                if anchor:
                    s+=(v^r[-1],)
                if s not in ids:
                    ids[s]=len(todo)
                    todo.append(s)
            row[ids[s]]+=1
        nxt.append(row)
    a=[64]+[0]*(len(ids)-1)
    for _ in range(n-1):
        b=[0]*len(a)
        for i,row in enumerate(nxt):
            for j,ways in row.items():
                b[j]+=a[i]*ways
        a=b
    return sum(a)


def report():
    support=factorial(64)//(64*factorial(7))
    C=[common(j) for j in range(2,8)]
    A=[common(j,True) for j in range(1,8)]
    laws={}
    for n in (16,32):
        m=n-2
        d=64**(32*m)
        p=[(-1)**i*comb(6,i+1)*F(x**m,d) for i,x in enumerate(C)]
        q=[(-1)**i*comb(7,i+1)*F(x**m,d) for i,x in enumerate(A)]
        laws[n]=dict(consensus_other_slot=float(sum(p)),
                     consensus_error_given_graph=float(sum(x/(i+2) for i,x in enumerate(p))),
                     anchor_has_consensus_match=float(sum(q)))
    return dict(layers=geometry(),per_sign=dict(Anchor=support,Consensus=7*support),
                structural_bits=[log2(support*i) for i in (1,7)],
                star_only_16_exact=float(F(1<<224,support)),
                universal_witness=tests(),mixed_word_counts=A,slot_word_counts=C,uniform=laws)


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,separators=(',',':')))
