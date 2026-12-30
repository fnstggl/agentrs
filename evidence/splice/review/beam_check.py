"""Synthetic audit of native future-fit search. No evaluation records are read."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import os

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch
from lab import future_fit, future_pairs

if __package__:
    from . import beam_reference as ref
else:
    import beam_reference as ref


def check(ok,why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(json.dumps(data,separators=(",",":"),sort_keys=True,
                             allow_nan=False).encode()).hexdigest()


def coefficients(a,rows,future,pair,term="both"):
    mask = ref.compatible(a,rows)
    if len({tuple(w) for w,y in rows}) == len(rows):
        tokens,known,order,sign = future_pairs.encode(rows,a,length=32)
        _,_,eligible = future_pairs.visible(torch.from_numpy(tokens[None]),
                                          torch.from_numpy(known[None]),a)
        np.testing.assert_array_equal(eligible[0].numpy(),mask)
        check(sign == rows[0][1], "visible sign")
        check(set(order) == set(range(a)),"visible alphabet")
    got = future_fit.costs(a,rows,future,pair,mask,term)
    want = ref.advantage(a,rows,future,pair,mask,term)
    for x,y in zip(got,want,strict=True):
        np.testing.assert_array_equal(x,y)
    return got


def exercise(a,rows,future,pair,s,width,alternate=False,term="both",brute=False):
    p,b = advantage = coefficients(a,rows,future,pair,term)
    proposed,scores,stats = future_fit.generate(a,rows,advantage,s,width,alternate)
    tables,weights,work = ref.reference(a,rows,advantage,s,width,alternate)
    check(stats == work, "work accounting")
    check(proposed == tables, "order or state introduction")
    np.testing.assert_array_equal(scores,weights)
    check(len(tables) == work["full"] <= width*s*s and
          work["tested"] == 1+work["proposals"] and
          work["largest"] <= width*s, "storage bound")
    check(all(scores[i] > scores[i+1] or
              (scores[i] == scores[i+1] and len(tables[i]) <= len(tables[i+1]))
              for i in range(len(scores)-1)), "raw descending order")
    orbits = {ref.orbit(a,op) for op in tables}
    check(len(orbits) == len(tables) and None not in orbits, "reachable names and uniqueness")
    if brute:
        check(not stats["pruned"] and orbits == ref.exhaustive(a,rows,s), "full support")
    discrepancy = 0.
    if tables:
        actual = future_fit.rerank(a,rows,tables,advantage)
        direct = np.array([ref.complete_score(a,rows,op,advantage) for op in tables])
        discrepancy = float(max(np.max(abs(actual-direct)),np.max(abs(scores-direct))))
        np.testing.assert_allclose(scores,direct,rtol=0,atol=2.e-12)
        np.testing.assert_allclose(actual,direct,rtol=0,atol=2.e-12)
        ops,heads,ends = future_fit.values(a,rows,tables)
        for op,head,dest,table in zip(ops,heads,ends,tables,strict=True):
            check(op[:len(table)].tolist() == table, "complete operation")
            check(head[:len(table)//a].tolist() == ref.head(a,table,rows),"majority head")
            check(dest.tolist() == [ref.endpoint(a,table,w) for w,y in rows],"paid endpoints")
    record = dict(a=a,rows=len(rows),states=s,width=width,alternate=alternate,term=term,
                  all_reachable_verified=brute,work=work,error=discrepancy,
                  hypotheses=digest([tables,scores.tolist()]))
    return record,tables,scores


def basic(a,rows,value,s=3,width=512,alt=False,brute=False):
    return exercise(a,rows,np.full((len(rows),a*(a+1)),value,dtype=float),
                    np.full((len(rows),len(rows)),.5),s,width,alt,brute=brute)


def adversarial():
    rows = [([0],0),([0,0],1),([1,0],0),([1,1],1),([0,0,0],1),([1,1,1],1)]
    wide,ops,scores = basic(2,rows,.75,brute=True)
    narrow,none,_ = basic(2,rows,.75,width=1)
    alternate,alt,_ = basic(2,rows,.75,width=1,alt=True)
    check(not none and len(ops)==18 and bool(alt), "selection and exhaustion counterexample")
    conflict = [([0],0),([0],1)]
    empty,no_models,_ = basic(2,conflict,.5,brute=True)
    check(not no_models, "contradictory copy")
    consistent = [([0],1),([0],1)]
    repeated,valid,_ = basic(2,consistent,.5,brute=True)
    check(bool(valid), "identical duplicate")
    # A covering, shortword force and all missing transitions on introduced states.
    free,unpaid,_ = basic(2,[([0],0)],.5,brute=True)
    check(any(len(x)==6 for x in unpaid) and any(len(x)==2 for x in unpaid),
          "complete unused cells")
    return dict(wide=wide,narrow=narrow,alternate=alternate,
                contradiction=empty,redundancy=repeated,free=free)


def numerical():
    rows = [([0,0],1),([1,1],0)]
    future = np.array([[1,.25,.25,.25,.75,0],[1,0,.25,0,.75,0]])
    pair = np.full((2,2),.5)
    record,tables,scores = exercise(2,rows,future,pair,3,512,brute=True)
    coeff = coefficients(2,rows,future,pair)
    rerank = future_fit.rerank(2,rows,tables[:2],coeff)
    high = [ref.complete_score(2,rows,op,coeff) for op in tables[:2]]
    # All terms are signed integer multiples of 1/24. Compare the exact
    # numerator to make equality independent of any summation algorithm.
    scaled = (np.zeros_like(pair),(4*future-2).astype(int))
    numerator = [int(ref.complete_score(2,rows,op,scaled)) for op in tables[:2]]
    check(numerator == [14,14] and high[0] == high[1],"exact mathematical tie")
    check(tables[:2] == [[1,1,2,1,0,1],[0,1,0,1]] and scores[0]>scores[1],
          "frozen binary64 preference")
    return dict(run=record, rows=rows, future=future.tolist(), pair=pair.tolist(),
                tables=tables[:2],native=scores[:2].tolist(),rerank=rerank.tolist(),
                accurate_sum=high,numerator=numerator,denominator=24)


def symmetry():
    # Odd label counts, complementary forecast, same named state introductions.
    rows = [([0],1),([1],0),([0,1,0],1)]
    flip = [(w,1-y) for w,y in rows]
    left,u,us = basic(2,rows,.75,brute=True)
    right,v,vs = basic(2,flip,.25,brute=True)
    check(u==v and left["work"] == right["work"],"odd-label complement")
    np.testing.assert_array_equal(us,vs)
    check(all([1-x for x in ref.head(2,t,rows)] == ref.head(2,t,flip)
              for t in u),"cold majority complement")
    # With a tie, the fill bit is zero in both orientations.
    rows = [([1,0,0],1),([0,0,1],0)]
    flip = [(w,1-y) for w,y in rows]
    even,x,_ = basic(2,rows,0,brute=True)
    opposite,y,_ = basic(2,flip,1,brute=True)
    check(x[0]!=y[0] and {tuple(t) for t in x} == {tuple(t) for t in y},
          "balanced-label fallback")
    # Renaming event indices transports the full support. A narrow beam may
    # cut different histories because ties favor the lower raw cell index.
    rows = [([1,0,1],0),([0,1],1)]
    swap = [([1-i for i in w],z) for w,z in rows]
    _,x0,_ = basic(2,rows,1,brute=True)
    _,y0,_ = basic(2,swap,1,brute=True)
    check({ref.orbit(2,t) for t in x0} == {ref.orbit(2,t,[1,0]) for t in y0},
          "event exchange transported support")
    normal,x1,_ = basic(2,rows,1,width=1)
    exchanged,y1,_ = basic(2,swap,1,width=1)
    check(bool(x1) and not y1, "width-one naming sensitivity")
    return dict(odd=[left,right],even=[even,opposite],even_winners=[x[0],y[0]],
                letter_counts=[len(x0),len(y0)],letter_narrow=[normal,exchanged])


def synthetic():
    rng = np.random.default_rng(762513)
    runs = []
    # Build arbitrary synthetic binary observations, retaining infeasible sets.
    # The positions of impossible observations are not filtered using the solver.
    for i in range(24):
        a = 2+i%2
        s = 2+i//8
        n = 3+i%6
        pool = [list(q) for d in range(1,5) for q in product(range(a),repeat=d)]
        ids = rng.choice(len(pool),size=n,replace=False)
        rows = [(pool[k],int(y)) for k,y in zip(ids,rng.integers(2,size=n),strict=True)]
        f = rng.random((n,a*(a+1)),dtype=np.float32)
        p = rng.random((n,n),dtype=np.float32)
        p = (p+p.T)/2
        brute = (s<=2 or (a==2 and s==3))
        width = 512 if brute else [1,4,48][i%3]
        for alt in (False,True):
            order = sorted(range(n),key=lambda j:(len(rows[j][0]),rows[j][0])) if alt else range(n)
            ordered = [rows[j] for j in order]
            record,_,_ = exercise(a,ordered,f[list(order)],p[np.ix_(order,order)],s,width,alt,
                                  term=("both","future","pair")[i%3],brute=brute)
            runs.append(record)
    # Two sizes representative of the diagnostic, generated independently.
    stream = list(product(range(3),repeat=4))
    examples = [list(stream[j])+[int(rng.integers(3)) for _ in range(i%4)]
                for i,j in enumerate(rng.permutation(len(stream))[:32])]
    for n in (16,32):
        rows = [(w,sum(w)%2) for w in examples[:n]]
        f,p = rng.random((n,12)),rng.random((n,n))
        p = (p+p.T)/2
        for alt in (False,True):
            order = sorted(range(n),key=lambda j:(len(rows[j][0]),rows[j][0])) if alt else range(n)
            runs.append(exercise(3,[rows[j] for j in order],f[list(order)],p[np.ix_(order,order)],
                                 4,48,alt)[0])
    # Endpoints of the supported size ranges, with a deliberately narrow beam.
    rows = [([i%8]*32,int(i%2)) for i in range(64)]
    runs.append(basic(8,rows,.625,s=8,width=1,alt=True)[0])
    rows = [([0]*k,0) for k in range(1,33)]
    runs.append(basic(1,rows,.25,s=8,width=512,brute=True)[0])
    runs.append(basic(1,[([0],1)],.5,s=1,width=1,brute=True)[0])
    return runs


def run():
    torch.set_num_threads(1)
    examples = synthetic()
    totals = Counter()
    for record in examples:
        totals.update(record["work"])
    check(all(r["work"]["pruned"] or r["all_reachable_verified"] for r in examples),
          "unchecked exhaustive case")
    totals["largest"] = max(x["work"]["largest"] for x in examples)
    return dict(synthetic=dict(runs=len(examples),
                    unpruned=sum(not x["work"]["pruned"] for x in examples),
                    brute_checked=sum(x["all_reachable_verified"] for x in examples),
                    total_work=totals,max_error=max(x["error"] for x in examples),
                    commitments=digest(examples)),
                adversarial=adversarial(),symmetry=symmetry(),numerical=numerical())


if __name__ == "__main__":
    print(json.dumps(run(),sort_keys=True,indent=2,allow_nan=False))
