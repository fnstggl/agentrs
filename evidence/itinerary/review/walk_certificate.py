"""Four-record functions, binary projection witnesses and purchase capacities."""
from itertools import permutations, product
from collections import Counter
from math import comb, log2
import json
import numpy as np


S=list(permutations(range(4)))
T=list(product(range(4),repeat=4))
ID=(0,1,2,3)
CYCLE=(1,2,3,0)
L=18
N=6**L


def check(value):
    if not value:
        raise ValueError('failed certificate')


def conjugate(p,h):
    return tuple(h[p[h.index(i)]] for i in range(4))


def representatives():
    seen=set()
    for p,q in product(S,repeat=2):
        if (p,q) in seen:
            continue
        yield p,q
        seen.update((conjugate(p,h),conjugate(q,h)) for h in S)
    check(len(seen)==24**2)


def probes():
    yield (1,2,3,3),(0,0,0,0)
    yield (0,0,0,0),(1,2,3,3)
    for i,j in np.random.default_rng(115029201).integers(256,size=(120,2)):
        yield T[i],T[j]


def read(pointers,word):
    dest=ID
    for i in word:
        dest=tuple(pointers[i][j] for j in dest)
    return dest


def transition():
    maps=np.array(T,dtype=np.uint8)
    return maps[:,maps] @ np.array([64,16,4,1],dtype=np.uint8)


def refine(cache,pages):
    # Binary codes read from the least significant bit to most.
    # Unequal hashes certify unequal behavior. Remaining ties require proof.
    trans=transition()
    for p,q in pages:
        action=trans[[T.index(p),T.index(q)]]
        state=np.array([T.index(ID)],dtype='u1')
        for level in cache[1:]:
            state=action[:,state].ravel()
            level*=np.uint64(83)
            level+=state


def ties(z,label):
    order=np.argsort(z,kind='stable')
    left,right=order[:-1],order[1:]
    same=z[left]==z[right]
    def text(index):
        return f'{index:018b}'[::-1]
    return sorted(tuple(sorted((text(i),text(j)))) for i,j in zip(label[left[same]],label[right[same]]))


def signatures():
    arrays=[np.zeros(2**n,dtype='u8') for n in range(L+1)]
    perms=list(representatives())
    refine(arrays,perms)
    # A symbol with count >=12 could be absent in an S4-equivalent word.
    cost=6*sum(comb(L,n)*5**(L-n) for n in range(12,L+1))
    lengths={}
    pop=np.array([i.bit_count() for i in range(2**L)],dtype='u8')
    for n,z in enumerate(arrays):
        tag=z+pop[:len(z)]*np.uint64(14142135623730951)
        _,h=np.unique(tag,return_counts=True)
        loss=int(h[h>1].sum())
        if loss:
            lengths[n]=loss
        cost+=15*loss*comb(L,n)*4**(L-n)
    extra=list(probes())
    refine(arrays,extra)
    for n,z in enumerate(arrays):
        # The true word count is an exact, separate coordinate.
        for k in range(n+1):
            pool=np.flatnonzero(pop[:len(z)]==k)
            r=ties(z[pool],pool)
            if n==18 and k in (1,17):
                a,b=('0','1') if k==1 else ('1','0')
                wanted=[tuple(sorted((a*2+b+a*15,a*14+b+a*3)))]
                check(r==wanted)
            else:
                check(not r)
    pool=np.flatnonzero((pop==3)|(pop==15))
    r=ties(arrays[-1][pool],pool)
    check(r==sorted([tuple(sorted((a*3+b*15,a*15+b*3))) for a,b in ('01','10')]))
    return dict(binary_representatives=len(perms),additional=len(extra),
                permutation_unresolved_counts=lengths,
                permutation_unique_at_least=N-cost,permutation_fraction_at_least=(N-cost)/N,
                same_count_merges=30,different_count_merges=30,full_behaviors=N-60)


def identities():
    m=transition()
    x=np.arange(256,dtype='u1')
    u=np.full(256,T.index(ID),dtype='u1')
    values=[]
    for t in range(19):
        values.append(u)
        u=m[x,u]
    check(all(np.array_equal(values[i],values[j])==
              (i==j or (min(i,j)>=3 and (i-j)%12==0))
              for i,j in product(range(19),repeat=2)))
    def run(parts):
        acc=np.full((256,256),T.index(ID),dtype='u1')
        for num,n in enumerate(parts):
            step=values[n][None,:] if num%2 else values[n][:,None]
            acc=m[step,acc]
        return acc
    check(np.array_equal(run([2,1,15]),run([14,1,3])))
    check(np.array_equal(run([15,3]),run([3,15])))
    return dict(checked_pairs=65536,same='x2 y x15 = x14 y x3',
                moved='x15 y3 = x3 y15')


def witness():
    # Identity first page, first root 1. Final page shifts by 1, root 0.
    w=[0,1,2,3,4,5]*3
    p0,p1=(ID,)*6,(CYCLE,)*6
    a=read(p0,w)
    b=read(p1,w)
    labels={'root':[0,1],'alias':[1,2],'restart':[b[0],b[1]],
            'thread':[b[a[1]],b[a[2]]]}
    check(len(set(map(tuple,labels.values())))==4)
    # x^12 y^6 and y^18 agree on every permutation page.
    singular=((2,)*4,)+(ID,)*5
    left,right=read(singular,[0]*12+[1]*6),read(singular,[1]*18)
    check(left!=right)
    # A fixed pair of starts can agree while a third start separates.
    z=(ID,(0,1,3,2))+(ID,)*4
    l,r=read(z,[0]*18),read(z,[0]*17+[1])
    check(l[:2]==r[:2] and l[2]!=r[2])
    # One pointer perturbation at root 0. The selected field occurs.
    pulse=read(((2,1,2,3),)+(ID,)*5,w)
    check(pulse[:2]==(2,1))
    return dict(normalized_after_probe=labels,singular=[left,right],two_starts=[l,r],
                pulse=[ID[:2],pulse[:2]])


def cycle_class(p):
    out=[]
    done=set()
    for i in range(4):
        if i in done:
            continue
        length=0
        while i not in done:
            done.add(i)
            length+=1
            i=p[i]
        out.append(length)
    return tuple(sorted(out))


def aliases(a,b):
    # Pair differs only by swapping x^a and y^b. Any common padding.
    classes=Counter(map(cycle_class,S))
    counts=Counter()
    for maps in product(S,repeat=2):
        u=read(maps,[0]*a+[1]*b)
        v=read(maps,[1]*b+[0]*a)
        counts[cycle_class(tuple(u[v.index(i)] for i in range(4)))]+=1
    # All relative changes even. Agreement on two starts implies equality.
    check(all(c in ((1,1,1,1),(1,3),(2,2)) for c in counts))
    q=counts[(1,1,1,1)]/576
    thread=sum((n/576)**2/classes[k] for k,n in counts.items())
    fresh=sum(n*k.count(1) for k,n in counts.items())/2304
    return dict(powers=[a,b],one_page=q,two_pages=thread,
                restart_survival=[q**n for n in (13,29)],
                thread_survival=[thread**n for n in (13,29)],
                fresh_restart_agree=fresh,fresh_thread_agree=.25+.75*((4*fresh-1)/3)**4)


def run():
    census=signatures()
    d=census['full_behaviors']
    return dict(walks=N,bits=log2(N),identity=identities(),certificate=census,
                laws_with_offsets=2+4*6+8*census['full_behaviors'],
                witnesses=witness(),swap=[aliases(a,b) for a,b in ((1,1),(4,4),(6,6))],
                permutation_transcripts={str(n):12**n for n in (12,13,29)},
                iid_lower_expected_distinct_alternatives={str(n):(d/N)*(d-1)*((d-12)/(12*(d-1)))**n for n in (13,29)})


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
