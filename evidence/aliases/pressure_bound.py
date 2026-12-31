"""Auditable information limits. No assessment or host imports."""
from fractions import Fraction
from math import comb,log2
import json
import numpy as np

if __package__:
    from . import pooled
else:
    import pooled


def shell(queries,worlds,allowance=1):
    # Each terminal transcript admits at most allowance candidate truths.
    remaining=allowance*(1<<queries)
    mass=0
    for k in range(queries+1):
        used=min(remaining,worlds*comb(queries,k))
        mass+=used*15**(queries-k)
        remaining-=used
    return Fraction(mass,worlds*16**queries)


def spectra():
    rules=pooled.rules()
    syntax=np.unique(rules)
    assert len(syntax)==660
    x=np.arange(4096,dtype='u4')
    fires=((syntax[:,None]>>12)&x)==(syntax[:,None]&4095)
    table=np.packbits(fires,axis=1).view('u8')
    def evaluate(rows):
        clauses=np.searchsorted(syntax,rows)
        return np.bitwise_or.reduce(table[clauses],axis=1)
    first=table[np.searchsorted(syntax,rules[0])]
    anchors=np.vstack([np.zeros((1,64),dtype='u8'),np.bitwise_or.accumulate(first,axis=0)])
    assert int(np.bitwise_count(anchors[4]).sum())==1695
    hist=np.zeros((5,4097),dtype=np.int64)
    for j in range(0,len(rules),8192):
        signatures=evaluate(rules[j:j+8192])
        for i,anchor in enumerate(anchors):
            gaps=np.bitwise_count(signatures^anchor).sum(axis=1,dtype=np.int64)
            hist[i]+=np.bincount(gaps,minlength=4097)
    assert (hist.sum(axis=1)==1247400).all() and hist[4,0]==1
    sizes=hist.cumsum(axis=1).max(axis=0)
    increments=np.diff(sizes,prepend=0)
    def sparse(row):
        return [(int(j),int(row[j])) for j in np.flatnonzero(row)]
    return sparse(hist[4]),sparse(increments)


def distance_lower(n,hist):
    population=sum(c for _,c in hist)
    distance=Fraction()
    ball=0
    for (d,c),(dnext,_) in zip(hist,hist[1:]):
        ball+=c
        distance+=(dnext-d)*(1-shell(n,population,ball))
    return distance/4096


def bound(n,hist,any_size):
    population=1247400
    direct=distance_lower(n,hist)
    flexible=distance_lower(n,any_size)
    # Any predictor induces a rule estimate by nearest expected clean output
    # within the disclosed mechanism and orientation.
    return dict(legal_trigger_error_lower=float(flexible),
                supplied_graph_population_upper={
                    k:float(1-flexible*affected/128/2) for k,affected in
                    [('Subscribe',43),('Share',86)]},
                exact_upper=float(shell(n,population)),
                mechanism_and_rule_upper=float(shell(n,population*2)),
                mean_full_trigger_error_lower=float(direct),
                unrestricted_population_accuracy_upper={
                    k:float(1-direct*affected/128/4) for k,affected in
                    [('Subscribe',43),('Share',86)]},
                same_mechanism_complete_rule_accuracy_upper={
                    k:float(1-direct*affected/128/2) for k,affected in
                    [('Subscribe',43),('Share',86)]})


def report():
    hist,any_size=spectra()
    p=1/16
    return dict(members=1247400,truth_table_weight=1695,distances=hist,
                max_ball_increments=any_size,
                min_positive=hist[1][0],entropy=log2(1247400),
                bits_per_query=1+p*log2(p)+(1-p)*log2(1-p),
                caps={str(n):bound(n-2,hist,any_size) for n in (16,32)})


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,separators=(',',':')))
