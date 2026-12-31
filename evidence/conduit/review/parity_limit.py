"""Exact all-pairs obstruction for one scalar threshold, no learner imports."""
from collections import Counter
from itertools import product
from math import comb
import json

# Each row alternates labels on the eight combinations of three binary
# choices. The columns hold two prefix states, two central masks, two
# suffix states and an integer multiplicity. Found by finite packing,
# validated directly below.
PACK=[
(1,2,26,53,2,5,127449),(1,2,42,37,2,5,127449),
(1,4,42,25,1,6,127449),(1,4,38,29,1,6,127449),
(1,6,50,21,1,2,127449),(1,6,58,13,1,2,127449),
(1,6,34,9,1,6,127449),(1,6,18,5,2,5,127449),
(1,6,34,5,5,6, 66402),(2,4,42,22,3,4,127449),
(2,4,41,23,3,4,127449),(2,5,52,11,2,4,127449),
(2,5,21,43,2,4,127449),(2,5,36,10,2,5,127449),
(2,5,20,9,3,4,127449),(2,5,20,10,3,5,66402),
(3,4,46,21,1,4,127449),(3,4,44,19,1,4,127449),
(3,4,36,17,1,6,127449),(3,4,40,18,3,4,127449),
(3,4,40,17,3,6,66402),(3,5,40,20,3,4,66402),
(3,6,34,17,1,6,66402),(5,6,10,5,2,5,66402)]


def layer(mask,states=7,reverse=False):
    result=0
    for j,d in product(range(3),range(2)):
        if mask>>(2*j+d)&1:
            a,b=j,(j+d)%3
            if reverse:
                a,b=b,a
            if states>>a&1:
                result|=1<<b
    return result


def classify(w):
    states=7
    for k in range(5):
        states=layer((w>>(6*k))&63,states)
    return int(bool(states))


def split(w):
    return [w&4095,w&~4095]


def ends(reverse):
    buckets=[[] for _ in range(8)]
    for w in range(4096):
        lo,hi=w&63,w>>6
        a,b=(hi,lo) if reverse else (lo,hi)
        s=layer(b,layer(a,7,reverse),reverse)
        buckets[s].append(w)
    return buckets


def certificate(rows):
    left,right=ends(False),ends(True)
    counts=Counter()
    total=0
    witness=[]
    for n,(a,b,j,k,u,v,weight) in enumerate(rows):
        assert a!=b and j!=k and u!=v and weight>0
        total+=weight
        labels=set()
        for i,r,t in product(range(2),repeat=3):
            pre,mid,post=(a,b)[i],(j,k)[r],(u,v)[t]
            outcome=int(bool(layer(mid,pre)&post))
            labels.add(outcome^i^r^t)
            counts[pre,mid,post]+=weight
            sample=left[pre][0]+(mid<<12)+(right[post][0]<<18)
            assert classify(sample)==outcome
            if n==0:
                witness.append(dict(bits=[i,r,t],through=sample,staged=split(sample),outcome=outcome))
        assert len(labels)==1
    for (pre,mid,post),needed in counts.items():
        assert needed<=len(left[pre])*len(right[post])
    assert sum(counts.values())==8*total
    return dict(minimum_errors=total,denominator=1<<30,
                through=total/(1<<30),staged=15*total/(16<<30),
                state_counts=list(map(len,left)),reverse_counts=list(map(len,right)),
                packed_cells=len(counts),parity_witness=witness)


def density():
    counts=Counter([(7,0)])
    for _ in range(5):
        fresh=Counter()
        for (pre,k),n in counts.items():
            for m in range(64):
                fresh[layer(m,pre),k+m.bit_count()]+=n
        counts=fresh
    total=1<<30
    assert sum(counts.values())==total
    active=[sum(counts[s,d] for s in range(1,8)) for d in range(31)]
    best=[comb(30,d)-y for d,y in enumerate(active)]
    threshold=next(d for d in range(31) if active[d]>=best[d])
    assert all((active[d]>=best[d])==(d>=threshold) for d in range(31))
    return dict(positive=sum(active),all=total,best_density=sum(map(max,active,best)),
                threshold=threshold,active_by_size=active)


if __name__=='__main__':
    print(json.dumps(dict(packing=certificate(PACK),density=density()),
                     sort_keys=True,separators=(',',':')))
