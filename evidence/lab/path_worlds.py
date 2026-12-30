"""Use admissible integer assignments as a distribution over predicted decisions."""
from bisect import bisect_right
from functools import lru_cache
from itertools import accumulate
from math import comb
from random import Random
import numpy as np
from .graph import check
from .path_search import public


@lru_cache(256)
def labeled(n,q):
    if n==0:
        return int(q==0)
    if q<n or q>8*n:
        return 0
    return sum(labeled(n-1,q-w) for w in range(1,9))


def split(parts):
    # parts = tuple of (members in one observational class, total mass).
    @lru_cache(None)
    def ways(j,left):
        if j==len(parts):
            return int(left==0)
        ids,q=parts[j]
        return sum(comb(len(ids),m)*labeled(m,q)*ways(j+1,left-m)
                   for m in range(1,min(len(ids),left,q)+1))
    return ways


def select(counts,rng):
    cumulative=list(accumulate(counts))
    return bisect_right(cumulative,rng.randrange(cumulative[-1]))


def materialize(parts,count,rng):
    ways=split(parts)
    check(ways(0,8)==count)
    law=[]
    for j,(ids,q) in enumerate(parts):
        left=8-len(law)
        m=1+select([comb(len(ids),d)*labeled(d,q)*ways(j+1,left-d)
                    for d in range(1,min(len(ids),left,q)+1)],rng)
        chosen=sorted(rng.sample(ids,m))
        for z,i in enumerate(chosen):
            w=1+select([labeled(m-1-z,q-a) for a in range(1,9)],rng)
            law.append((i,w))
            q-=w
        check(q==0)
    check(len(law)==8)
    return tuple(sorted(law))


def draw(profiles,n,seed):
    rng=Random(seed)
    cum=list(accumulate(count for parts,count in profiles))
    return [materialize(*profiles[bisect_right(cum,rng.randrange(cum[-1]))],rng)
            for _ in range(n)]


def responses(laws,x):
    ids,w=np.array(laws,dtype=np.int32).transpose(2,0,1)
    return np.rint(1000*np.einsum('ijk,ij->ik',x.T[ids],w)/w.sum(1)[:,None]).astype(int)


def predict(profiles,groups,observed,meter):
    # Both streams are independent of host tape, class, instrument and grader.
    posterior=draw(profiles,512,71803)
    pool=draw(profiles,256,21947)
    x=public()[:,:468]
    check(np.all(responses(posterior+pool,observed)==meter))
    raw=responses(posterior,x)
    predictions=responses(pool,x)
    col=np.arange(len(x))
    histogram=np.zeros((len(x),1001),np.int32)
    np.add.at(histogram,(col[None,:],raw),1)
    cdf=np.pad(histogram.cumsum(1),((0,0),(1,0)))
    bins=np.arange(1001)
    utility=cdf[:,np.minimum(bins+21,1001)]-cdf[:,np.maximum(bins-20,0)]
    def values(reply):
        return utility[col,reply].sum(-1)
    scores=values(predictions)
    i=int(scores.argmax())
    center=int(np.square(predictions-raw.mean(0)).sum(1).argmin())
    law=list(pool[i])
    initial=int(scores[i])
    score=initial
    substitutions=0
    tested=0
    lookup={j:g for g in groups for j in g}
    for _ in range(3):
        changed=False
        for pos in range(8):
            atom,w=law[pos]
            options=[k for k in lookup[atom] if k not in dict(law)][:2048-tested]
            if not options:
                continue
            tested+=len(options)
            # Preserve gains and every paid reading exactly.
            numerator=sum(x[:,k]*v for k,v in law)
            shift=w*(x[:,options].T-x[:,atom])
            replies=np.rint(1000*(numerator+shift)/sum(dict(law).values())).astype(int)
            rates=values(replies)
            best=int(rates.argmax())
            if rates[best]>score:
                score=int(rates[best])
                law[pos]=(options[best],w)
                changed=True
                substitutions+=1
        if not changed or tested>=2048:
            break
    check(np.all(responses([law],observed)==meter))
    return dict(best=sorted(law),pool=list(pool[i]),mean=list(pool[center]),random=list(pool[0])),dict(
        quadrature=[initial,score,int(scores[center]),int(scores[0]),int(utility.max(1).sum())],
        changes=substitutions,substitutes=tested,words=768*(len(x)+len(meter))+len(meter)+len(x)*tested)
