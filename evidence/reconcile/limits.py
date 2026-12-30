"""Exact cell-probability diagnostics for the nine-channel report model.

Only the public laws enter. No wiring draws, training data, or score rows.
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations_with_replacement,product
from fractions import Fraction
from math import comb,factorial,gcd,prod
import json


LAWS = ("direct","range","peak")
CUT = {"direct":((1,1,1,1),5),"range":((6,5,6,8),26),"peak":((21,15,12,10),56)}


def check(ok):
    if not ok:
        raise ValueError("inconsistent finite bound")


def function(law,x,z):
    return x if law=="direct" else abs(x-z) if law=="range" else max(x,z)


def frequencies(law):
    values = [function(law,x,z) for x,z in product(range(4),repeat=2)]
    return tuple(values.count(i) for i in range(4))


def histogram_accuracy(groups):
    """Compare exact masses by sufficient-category counts for nine channels.
    Each input pair is two integer masses over a common denominator.
    """
    denom = sum(a for a,b in groups)
    check(denom==sum(b for a,b in groups))
    compressed = {}
    for a,b in groups:
        d = gcd(a,b)
        j = a//d,b//d
        m,n = compressed.get(j,(0,0))
        compressed[j] = m+a,n+b
    tables = list(compressed.values())
    correct = ties = total = 0
    worlds = 0
    for seq in combinations_with_replacement(range(len(tables)),9):
        counts = Counter(seq)
        orders = factorial(9)//prod(factorial(c) for c in counts.values())
        yes = prod(tables[j][0]**k for j,k in counts.items())
        no = prod(tables[j][1]**k for j,k in counts.items())
        correct += orders*max(yes,no)
        total += orders*(yes+no)
        ties += int(yes==no)
        worlds += 1
    check(total==2*denom**9)
    return Fraction(correct,total),worlds,ties


def threshold(law):
    nums = frequencies(law)
    weights,cut = CUT[law]
    levels = sorted(set(nums))
    gain = [weights[nums.index(n)] for n in levels]
    negative,positive = [],[]
    for k in range(10):
        for marks in combinations_with_replacement(levels,k):
            left = 2**9*prod(24+n for n in marks)
            right = 5**9*prod(marks)
            check(left!=right)
            row = [marks.count(q) for q in levels]
            score = sum(a*b for a,b in zip(row,gain,strict=True))
            check((score>=cut)==(left>right))
            (positive if left>right else negative).append(row)
    # Sort by increasing unconditional mass, then search nonincreasing weights.
    tested = 0
    minimum = None
    for high in range(1,max(weights)+1):
        for tail in combinations_with_replacement(range(high,0,-1),len(levels)-1):
            tested += 1
            w = (high,*tail)
            # Tight witnesses first for inexpensive early termination.
            bad = max(sum(a*b for a,b in zip(row,w)) for row in negative)
            if any(sum(a*b for a,b in zip(row,w))<=bad for row in positive):
                continue
            minimum = (w,bad+1)
            break
        if minimum:
            break
    check(minimum==(tuple(gain),cut))
    return dict(weights=weights,cut=cut,negative=len(negative),
                positive=len(positive),sorted_vectors_tested=tested)


def known(law):
    nums = frequencies(law)
    # The mismatch bin has one common ratio. Others record the observed hit level.
    miss = 256-sum(n*n for n in nums)
    groups = [(2*miss,5*miss)]+[(n*(48+2*n),5*n*n) for n in nums]
    full,n,ties = histogram_accuracy(groups)
    check(not ties)
    unweighted = histogram_accuracy([groups[0],(1280-2*miss,1280-5*miss)])[0]
    weights,cut = CUT[law]
    def power(link):
        dist = [1]
        for _ in range(9):
            new = [0]*(len(dist)+max(weights))
            for score,v in enumerate(dist):
                for w,mass in zip((0,*weights),groups,strict=True):
                    new[score+w] += v*mass[link]
            dist = new
        check(sum(dist)==1280**9)
        return sum(dist[cut:])
    tp,fp = power(0),power(1)
    check((1+Fraction(tp-fp,1280**9))/2==full)
    return dict(best=str(full),accuracy=float(full),hit_count_only=float(unweighted),
                true_positive=float(Fraction(tp,1280**9)),false_positive=float(Fraction(fp,1280**9)),
                histograms=n,ties=ties)


def drop(law):
    """Supply X and B, correct wiring, and any independent nuisance vector."""
    nums = frequencies(law)
    def both(x,b):
        d = sum(function(law,x,v)==b for v in range(4))
        return 12*d+2*nums[b],5*nums[b]
    full,worlds,ties = histogram_accuracy([both(x,b) for x,b in product(range(4),repeat=2)])
    linked = sum(both(i,i)[0] for i in range(4))
    aligned = histogram_accuracy([(linked,80),(320-linked,240)])[0]
    return dict(known_x=str(full),accuracy=float(full),histograms=worlds,ties=ties,
                aligned_equal=float(aligned))


def compositions(n,limit=9):
    if not n:
        yield ()
    for size in range(min(n,limit),0,-1):
        for rest in compositions(n-size,size):
            yield (size,*rest)


def equal_comparisons(law):
    """Best decisions from the nine identity comparisons X_i==B_i alone."""
    nums = frequencies(law)
    yes = [[12*sum(function(law,t,v)==s for v in range(4))+2*nums[s] for t in range(4)]
           for s in range(4)]
    no = [[80-v for v in row] for row in yes]
    @lru_cache(1024)
    def cycle(bits):
        # Products around the cycle. Start by fixing one current value.
        total = 0
        for start in range(4):
            a = [int(i==start) for i in range(4)]
            for bit in bits:
                matrix = yes if bit else no
                a = [sum(a[i]*matrix[i][j] for i in range(4)) for j in range(4)]
            total += a[start]
        return total
    denominator = 320**9
    by_size = Counter()
    scores = {}
    for shape in compositions(9):
        # Number of permutations with this cycle type.
        multiplicity = factorial(9)//prod(k**c*factorial(c) for k,c in Counter(shape).items())
        linked = 0
        score = 0
        for pattern in product(range(2),repeat=9):
            current = 1
            j = 0
            for size in shape:
                current *= cycle(pattern[j:j+size])
                j += size
            linked += current
            hits = sum(pattern)
            null = 80**hits*240**(9-hits)
            score += max(current,null)
            by_size[hits] += current*multiplicity
        check(linked==denominator)
        scores[shape] = score,multiplicity
    check(sum(by_size.values())==denominator*factorial(9))
    check(sum(m for s,m in scores.values())==factorial(9))
    blind = sum(max(by_size[k],factorial(9)*comb(9,k)*80**k*240**(9-k)) for k in range(10))
    informed = sum(s*m for s,m in scores.values())
    return dict(shape_count=len(scores),min=min(s for s,m in scores.values())/(2*denominator),
                max=max(s for s,m in scores.values())/(2*denominator),
                prior_mean_with_p=informed/(2*denominator*factorial(9)),
                no_wiring_one_pair=blind/(2*denominator*factorial(9)),
                identity=scores[(1,)*9][0]/(2*denominator))


REDUCED = {
    "range":(((41,31,41,62),(41,49,41,0),(41,49,41,0),(41,31,41,62)),369),
    "peak":(((597,337,242,190),(0,494,242,190),(0,0,468,190),(0,0,0,456)),2530)}


def reduced(law):
    table,cut = REDUCED[law]
    nums = frequencies(law)
    kinds = {}
    for x,b in product(range(4),repeat=2):
        d = sum(function(law,x,z)==b for z in range(4))
        ratio = Fraction(12*d+2*nums[b],5*nums[b])
        check(kinds.setdefault(ratio,table[x][b])==table[x][b])
    ties = trials = 0
    for seq in combinations_with_replacement(kinds,9):
        odds = prod(seq)
        test = sum(kinds[r] for r in seq)>=cut
        check(test==(odds>=1))
        trials += 1
        ties += int(odds==1)
    return dict(scores=table,cut=cut,histograms=trials,ties=ties)


def odds(law,observed,calculated):
    weights,cut = CUT[law]
    nums = frequencies(law)
    score = 0
    ratio = Fraction(1)
    for b,v in zip(observed,calculated,strict=True):
        ratio *= Fraction(2*nums[b]+48*(b==v),5*nums[b])
        score += weights[b]*(b==v)
    check((score>=cut)==(ratio>=1))
    return dict(odds=str(ratio),linked=score>=cut,score=score)


def witnesses():
    # All columns constant. These cases work regardless of both permutations.
    out = {}
    for law in ("range","peak"):
        left = [1]*9
        seen = [2]*9
        def given(value):
            calc = [function(law,x,value) for x in left]
            return odds(law,seen,calc)
        first = given(1)
        second = given(3 if law=="range" else 2)
        check(not first["linked"] and second["linked"])
        out[law] = [first,second]
    x = [0,1,0,1,0,1,0,1,2]
    shifted = x[1:]+x[:1]
    other = [3]*9
    check(all(s!=u!=v for s,u,v in zip(shifted,x,other)))
    out["direct_shift"] = [odds("direct",other,shifted),odds("direct",shifted,shifted)]
    return out


def run():
    out = {}
    for law in LAWS:
        practical = known(law)
        limited = drop(law)
        start = equal_comparisons(law)
        check(start["identity"]==limited["aligned_equal"])
        out[law] = dict(full=practical,threshold=threshold(law),hidden=limited,starting=start)
    return dict(laws=out,omitted={law:reduced(law) for law in REDUCED},aliases=witnesses())


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
