"""Synthetic endpoints and exact third-order recovery on legal six-seat fixtures."""
from itertools import permutations, product
from pathlib import Path
import argparse
import json
import numpy as np
if __package__:
    from .read_tapes import tally, check, weights, archive
else:
    from read_tapes import tally, check, weights, archive


def parity():
    out=[[],[]]
    for bits in product(range(2),repeat=3):
        seat=[2*j+(b^f) for j,b in enumerate(bits) for f in (0,1)]+[6,7]
        out[sum(bits)%2].append(seat)
    return [z+[list(range(8))]*2 for z in out]


def collision():
    x=list(range(8))
    a=[x,[1,0,3,2,4,5,6,7]]+[x]*4
    b=[[0,1,3,2,4,5,6,7],[1,0,2,3,4,5,6,7]]+[x]*4
    return a,b


def witness(a,b,m):
    grid=np.column_stack((np.arange(1,256),)*3)
    check(np.array_equal(tally([0,a],grid),tally([0,b],grid)))
    votes=[tally([1,p],[m])[0,-1].tolist() for p in (a,b)]
    check(votes[0]!=votes[1])
    return dict(offers=m,counts=votes)


def third(profile):
    # A coordinate label 0,1,2,3 requires no bound, after i, after j, after k.
    t=np.indices((4,)*5).reshape(5,-1).T
    positions=np.argsort(profile,axis=1)
    tests=0
    for i,j,k in permutations(range(8),3):
        free=sorted(set(range(8))-{i,j,k})
        bits=1 << np.array(free)
        m=(t==3)@bits+2**k
        n=(t==2)@bits+2**k+2**j
        p=(t==1)@bits+2**j+2**i
        x=np.vstack((np.column_stack((m,n,p)),np.column_stack((n,n,p))))
        end=tally([1,profile],x)[:,-1,i]
        tests+=len(x)
        z=(end[:1024]-end[1024:]).reshape((4,)*5)
        # Recover exact gap assignment by finite differences on half-interval counts.
        for axis in range(5):
            tmp=np.moveaxis(z,axis,0)
            tmp[:-1]=tmp[:-1]-tmp[1:]
        actual=np.zeros_like(z)
        for order in positions:
            if order[i]<order[j]<order[k]:
                slots=np.searchsorted(order[[i,j,k]],order[free])
                actual[tuple(slots)]+=1
        check(np.array_equal(z,actual),'third moments')
    return tests


def swap(profile):
    # A common proper prefix set with distinct orders on both sides.
    for i,j in permutations(range(6),2):
        r,s=profile[i],profile[j]
        for cut in range(2,7):
            u,v=r[:cut],s[:cut]
            w,z=r[cut:],s[cut:]
            if sorted(u)!=sorted(v) or u==v or w==z:
                continue
            def inversion(x,y):
                return next((a,b) for a,b in permutations(x,2)
                            if x.index(a)<x.index(b) and y.index(a)>y.index(b))
            a,b=inversion(u,v)
            c,d=inversion(w,z)
            q=profile.copy()
            q[i],q[j]=u+z,v+w
            m=[2**c+2**d]*2+[2**a+2**b+2**c]
            return dict(seats=[i,j],cut=cut,**witness(profile,q,m))


def audit(root):
    a,b=collision()
    p,q=parity()
    x=np.arange(1,256)
    grid=np.column_stack((x.repeat(255),np.tile(x,255)))
    # Two ticks equal the legal history with the first offer repeated.
    check(np.array_equal(tally([1,p],grid),tally([1,q],grid)))
    receipts=dict(static_all_255=witness(a,b,[12,12,7]),sticky_all_65025=witness(p,q,[48,28,7]),
                  third_order_queries_per_profile=third(p))
    # Gate reconstruction of registered devices on the availability of a measured tape.
    if root:
        tapes=archive(root,'buy-plain')
        receipts['swaps']={str(t['g']):swap(weights(t['g'],t['k'])[0][1]) for t in tapes if t['k']=='Static'}
    return receipts


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(json.dumps(audit(p.parse_args().root),indent=2,sort_keys=True))
