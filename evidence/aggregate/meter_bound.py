"""Exact counting and derivative certificates. No acquisition or case data."""
from fractions import Fraction
from itertools import permutations
from math import comb,isqrt
import json


def verify(value):
    if not value:
        raise ValueError("invalid certificate")


def bounds():
    triples=tuple(permutations(range(12),3))
    # Columns of the mixed derivative on (a7,b7,b8,c8). The two
    # unordered pairs determine the middle flag by intersection.
    seen=set()
    for a,b,c in triples:
        left,right={a,b},{b,c}
        verify(left&right=={b})
        seen.add((tuple(sorted(left)),tuple(sorted(right))))
    verify(len(seen)==len(triples)==1320)
    support=comb(len(triples),8)
    leaves=9**14
    delta=Fraction(leaves,support)
    coarse=6**8*delta
    disagreement=(2-delta-coarse)/16
    # Upper endpoint on the mean accuracy from A^2+(1-A)^2/8
    # <= 1-disagreement. Round upwards using integer inequalities.
    def upper(f):
        return -(-f.numerator//f.denominator)
    scale=10**12
    sq=8*(8-9*disagreement)
    root=isqrt(upper(sq*scale*scale))+1
    cap=upper(Fraction(scale+root,9))
    verify(Fraction((9*cap-scale)**2,scale**2)>=sq)
    return dict(triples=len(triples),distinct_mixed=len(seen),supports=support,
                transcript_limit=leaves,matching=str(delta),profile_matching=str(coarse),
                pair_disagreement_lower=str(disagreement),scale=scale,
                accuracy_upper=cap,unmodified_upper=upper((1-disagreement)*scale))


if __name__=="__main__":
    print(json.dumps(bounds(),sort_keys=True,separators=(",",":")))
