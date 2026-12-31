"""Worst-case aliases and a source-prior bound on all-input identification."""
from collections import Counter
from itertools import product
from fractions import Fraction
import json


def signature(column,mode):
    position=list(range(0,12,2))
    code=[]
    for _ in range(5 if mode==1 else 1):
        request=[(v+d)%13 for v,d in zip(position,column)]
        counts=Counter(request)
        position=[old if mode==1 and counts[p]>1 else p for old,p in zip(position,request)]
        bins=Counter(position)
        total=[sum(bins[(i+j)%13] for j in range(4)) for i in range(13)]
        # y[p]-y[p+1] fixes differences between bins separated by four.
        assert all(total[i]-total[(i+1)%13]==bins[i]-bins[(i+4)%13] for i in range(13))
        code.extend(total)
        if mode!=1:
            recovered=sorted(-1 if v==12 else v for v in position)
            assert tuple(v-2*j for j,v in enumerate(recovered))==column
    return tuple(code)


def bound(mode):
    distribution=Counter(signature(col,mode) for col in product((-1,0,1),repeat=6))
    histogram=Counter(distribution.values())
    product_counts=Counter({1:1})
    for _ in range(7):
        new=Counter()
        for m,number in product_counts.items():
            for size,freq in histogram.items():
                new[m*size]+=number*freq
        product_counts=new
    assert sum(n*m for m,n in product_counts.items())==3**42
    left=7**14
    covered=0
    for mass,multiplicity in sorted(product_counts.items(),reverse=True):
        take=min(left,multiplicity)
        covered+=mass*take
        left-=take
    assert left==0
    return dict(single_column_classes=len(distribution),multiplicities=dict(histogram),
                signatures=len(distribution)**7,possible_16_transcripts=7**14,
                numerator=covered,denominator=3**42,upper_bound=float(Fraction(covered,3**42)))


if __name__=='__main__':
    print(json.dumps({k:bound(i) for i,k in enumerate(('Direct','Yield','Dwell'))},
                     sort_keys=True,separators=(',',':')))
