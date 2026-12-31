"""Behavioral orbits of labeled footprint assignments for the ordered cache rules."""
from collections import Counter
from itertools import combinations_with_replacement, product
from fractions import Fraction
from math import factorial,prod,log2,comb
from functools import lru_cache
import json

def clipped(total):
    return max(16,min(total,19))

def mult(counts):
    return factorial(sum(counts))//prod(map(factorial,counts))

@lru_cache(None)
def histograms(bounds,k):
    out=[]
    for seq in combinations_with_replacement(range(len(bounds)),k):
        hist=tuple(seq.count(i) for i in range(len(bounds)))
        if all(x<=y for x,y in zip(hist,bounds)):
            out.append(hist)
    return out

def profiles(n,smallest=4):
    if smallest==8:
        yield (n,)
        return
    for count in range(n+1):
        for tail in profiles(n-count,smallest+1):
            yield (count,*tail)

def canonical(counts):
    # Two size levels merge iff no common two- or three-file complement
    # distinguishes them. The relation is transitive by permutation symmetry.
    present=[x for x in range(5) if counts[x]]
    blocks=[]
    for i in present:
        separate=False
        if blocks:
            j=blocks[-1][-1]
            rest=tuple(min(3,n-int(z==i or z==j)) for z,n in enumerate(counts))
            for k in (2,3):
                for h in histograms(rest,k):
                    total=4+sum(x*f for x,f in zip(h,range(4,9)))
                    if clipped(total+i)!=clipped(total+j):
                        separate=True
                        break
                if separate:
                    break
        if not blocks or separate:
            blocks.append([])
        blocks[-1].append(i)
    weights=tuple(sum(counts[i] for i in b) for b in blocks)
    prefix=[]
    for b in blocks:
        sums=[0]
        for i in b:
            for _ in range(min(4,counts[i])):
                sums.append(sums[-1]+4+i)
        prefix.append(sums)
    signature=tuple(clipped(sum(a[i] for a,i in zip(prefix,h)))
                    for k in (3,4) for h in histograms(tuple(min(4,s) for s in weights),k))
    return weights,signature

def census(n=20):
    bucket=Counter()
    for p in profiles(n):
        sig=canonical(p)
        a,r=divmod(mult(p),mult(sig[0]))
        if r:
            raise ArithmeticError('orbit ratio')
        bucket[sig]+=a
    sizes=Counter()
    for (weights,_),count in bucket.items():
        sizes[count]+=mult(weights)
    total=5**n
    if sum(k*v for k,v in sizes.items())!=total:
        raise ArithmeticError('total mass')
    return dict(files=n,assignments=total,behavior_classes=sum(sizes.values()),
            behaviors_up_to_relabeling=len(bucket),largest_class=max(sizes),
            singleton_assignments=sizes[1],unambiguous_probability=sizes[1]/total,
            max_exact_size_recovery=sum(sizes.values())/total,
            entropy_bits=log2(total)-sum(k*v*log2(k) for k,v in sizes.items())/total,
            size_histogram=dict(sorted(sizes.items())) if n<10 else dict(sizes.most_common(8)))


def sparse_mass():
    # Count ordered footprints by the number of distinct
    # (three-file subset, capacity) pairs admitting a hit.
    bins=Counter()
    for profile in profiles(20):
        sizes=[i for i,n in enumerate(profile,4) for _ in range(n)]
        if sum(sizes[:4])<=18:
            continue
        k=0
        for h in histograms(tuple(min(3,x) for x in profile),3):
            total=sum(v*i for i,v in enumerate(h,4))
            k+=(19-clipped(total))*prod(comb(n,r) for n,r in zip(profile,h))
        bins[k]+=mult(profile)
    return bins


def prior_challenge():
    counts=sparse_mass()
    total=5**20
    triples=comb(20,3)
    den=3*triples
    if counts[0]!=census()['largest_class']:
        raise ArithmeticError('two-file class')
    prefix=Fraction(53*19,1200)*Fraction(46*18,1200)*Fraction(140+39,1200)
    out={}
    for n in (16,32):
        opportunities=7*(n-2)
        # Uniformly relabel the profile. Averaged over relabeling and
        # capacities, first disagreement has probability at most 7mk/3420.
        no_signal={k:Fraction(v*(den-opportunities*k),total*den)
                   for k,v in counts.items() if k and opportunities*k<den}
        # Even before restricting to non-detection, the mass making a
        # given triple fit at any capacity is smaller than the all-two class.
        maximum=Fraction(sum(counts[k]*k for k in no_signal),triples)
        if maximum>counts[0]:
            raise ArithmeticError('baseline does not dominate')
        difficulty=sum(v*k for k,v in no_signal.items())
        harm=prefix*difficulty/(den*32)
        out[n]=dict(max_active_pair_count=max(no_signal),
                    fits_per_triple_upper=int(maximum),
                    full_exact_failure_min=float(sum(no_signal.values())),
                    full_mae_min=float(harm))
    return dict(all_two=counts[0],first_return_mass=float(prefix),deadlines=out)


if __name__=='__main__':
    print(json.dumps(dict(census=census(),bounds=prior_challenge()),sort_keys=True,separators=(',',':')))
