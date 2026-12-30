"""Finite-source bounds for a sum of eight indicators. No measured records."""
from collections import Counter
from itertools import product
from math import comb, fsum, log2, perm
import json

N = 1320
TOTAL = comb(N,8)


def entropy(k):
    p = (comb(k,n)*comb(N-k,8-n)/TOTAL for n in range(9))
    return fsum(-x*log2(x) for x in p if x)


def firing_counts():
    """Count all 2^48 iid four-press queries by number of store atoms firing."""
    out = Counter()
    for h in range(13):
        # For each channel absent on the last mask, classify its last set
        # bit among the first three masks, with zero for no earlier mark.
        for n3 in range(13-h):
            for n2 in range(13-h-n3):
                for n1 in range(13-h-n3-n2):
                    mult = comb(12,h)*comb(12-h,n3)*comb(12-h-n3,n2)*comb(12-h-n3-n2,n1)
                    dist = Counter({h*(h-1)*(h-2):mult})
                    later = 0
                    for m in (n3,n2,n1):
                        terms = Counter()
                        for i,j in product(range(h+1),range(later+1)):
                            extra = m*((h-1)*i+h*(m+j-1))
                            terms[extra] += comb(h,i)*comb(later,j)
                        nxt = Counter()
                        for x,num in dist.items():
                            for y,mul in terms.items():
                                nxt[x+y] += num*mul
                        later += m
                        dist = nxt
                    out.update(dist)
    if sum(out.values())!=2**48 or sum(k*n for k,n in out.items())*64!=15*N*2**48:
        raise ValueError("counting")
    return out


def evaluate():
    raw = log2(TOTAL)
    cycles = comb(8,2)*19/(N-1)+fsum(perm(12,r)*perm(8,r)*20**r/(2*r*perm(N,r))
                                      for r in range(3,9))
    refinement = 56*20/(N-1)*log2(66)+2*cycles+comb(8,2)*109/(N-1)
    static_alias = 1-12*sum(comb(110,i)*comb(1210,8-i) for i in range(5,9))/TOTAL
    s = 9**14/TOTAL
    unordered = s*6**8
    selected = refinement/18.5+s*2**18.5
    dist = firing_counts()
    iid = fsum(entropy(k)*n for k,n in dist.items())/2**48
    peak = max(map(entropy,range(N+1)))
    return dict(named=TOTAL,named_bits=raw,plain_classes=comb(19,8),
                plain_has_select_alias=static_alias,select_cycle_bound=cycles,
                select_refinement_bits=refinement,select_class_entropy_min=raw-refinement,
                store_exact16=s,store_histogram16=unordered,select_exact16=selected,
                store_accuracy16=1-(2-s-unordered)/16,select_accuracy16=1-(1-selected)/4,
                arbitrary_store16=1-(2-s-unordered)/32,arbitrary_select16=1-(1-selected)/8,
                max_fixed_bits=peak,iid_store_bits=iid,iid_store_32_residual_min=raw-30*iid)


if __name__=='__main__':
    print(json.dumps(evaluate(),sort_keys=True,separators=(',',':')))
