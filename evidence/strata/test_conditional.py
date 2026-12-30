"""Direct integer checks of clipped multiplicities, agreement and prediction bounds."""
from collections import Counter
from fractions import Fraction
from itertools import product
import unittest

if __package__:
    from . import conditional as c
    from . import active_bound as active
else:
    import conditional as c
    import active_bound as active


def paths(n):
    for start in range(12):
        for jumps in product((-1,0,1), repeat=n-1):
            p = [start]
            for d in jumps:
                p.append(max(0,min(11,p[-1]+d)))
            yield p


def occupied(a,b):
    return sum(1 << (12*x+y) for x,(u,v) in enumerate(zip(a,b)) for y in range(12)
               if abs(y-u)<=1 or abs(y-v)<=1)


def direct(mask, mode, word):
    previous = False
    value = 0
    for t in word:
        hit = bool(mask & (1 << t))
        if hit and not (mode and previous):
            value += 1
        previous = hit
    return value


def agreement(x, y, shared, m, k):
    category = {(0,0):192-x-y-shared, (1,0):x, (0,1):y, (1,1):shared}
    front = {(0,0,0):1}
    for _ in range(48):
        nxt = Counter()
        for (a,b,d),count in front.items():
            for (u,v),mass in category.items():
                if mass:
                    first = int(u and not (m and a))
                    second = int(v and not (k and b))
                    nxt[u,v,d+first-second] += count*mass
        front = nxt
    assert sum(front.values()) == c.WORDS
    return sum(w for (_,_,d),w in front.items() if d==0)


class TestConditional(unittest.TestCase):
    def test_raw_proposal_strings(self):
        # Ordered, labeled pairs with no deduplication before clipping.
        counts = Counter(occupied(a,b) for a,b in product(paths(3), repeat=2))
        self.assertEqual(sum(counts.values()), (12*9)**2)
        self.assertGreater(max(counts.values()), 4)
        for mask, expected in counts.items():
            self.assertEqual(active.weight(mask, 3), expected)

    def test_fixed_walk_opening(self):
        first = [10,11,11,10]
        fixed = occupied(first, [0,0,0,0])
        words = [[192]*32] + [[12*(i%4),192]*16 for i in range(7)]
        prefix = [[w,direct(fixed,1,w)] for w in words]
        suffix = [[[0,0]+[192]*30,1], [[0,192,12]+[192]*29,2]]
        initial, keep = Counter(), Counter()
        for second in paths(4):
            mask = occupied(first,second)
            if all(direct(mask,0,w)==y for w,y in prefix):
                initial[mask] += 1
                for mode in (0,1):
                    if all(direct(mask,mode,w)==y for w,y in suffix):
                        keep[mask,mode] += 1
        self.assertGreater(len(keep), 1)
        self.assertGreater(max(keep.values()), 1)
        for split in (1,2,3):
            found = c.opening(first, prefix, split)
            self.assertEqual(initial,found)
            self.assertEqual(keep,c.hypotheses(found,suffix))

    def test_word_counts(self):
        for x,y,z in ((0,0,48),(3,7,62),(96,96,0)):
            for a,b in product((0,1),repeat=2):
                self.assertEqual(c.agree(x,y,z,a,b), agreement(x,y,z,a,b))

    def test_bounds(self):
        # Exhaust the response partitions on four equally likely queries.
        queries = [(0,0,1,1),(0,1,1,2),(2,0,1,1),(0,0,0,0)]
        for weights in ((4,3,2,1),(2,2,2,2),(12,3,3,2)):
            rows = [0]*4
            optimum = 0
            for q in queries:
                by_answer = Counter()
                for y,w in zip(q,weights):
                    by_answer[y] += w
                optimum += max(by_answer.values())
                for i,y in enumerate(q):
                    rows[i] += by_answer[y]*(c.WORDS//4)
            true = Fraction(optimum,4*sum(weights))
            lo, hi = c.interval(weights,rows,3)
            self.assertLessEqual(lo,true)
            self.assertGreaterEqual(hi,true)
            if max(weights)*2 >= sum(weights):
                self.assertEqual((lo,hi),(true,true))

    def test_terminal_partition(self):
        a, b = occupied([0]*16,[1]*16), occupied([10]*16,[11]*16)
        posterior = {(a,0):1,(b,0):1}
        _, identical = c.assess(posterior, [[192]*32]*16)
        self.assertEqual(identical[0:2], identical[2:4])
        _, separated = c.assess(posterior, [[0]*32]*16)
        self.assertEqual(separated[0:2], identical[0:2])
        self.assertEqual(separated[2:4], (1,1))
        self.assertGreater(separated[4],0)

    def test_reject_incomplete_or_bad_weight(self):
        with self.assertRaises(AssertionError):
            active.posterior(dict(complete=False), [])
        with self.assertRaises(AssertionError):
            active.posterior(dict(complete=True,count=1,weights=[1],
                              witnesses=[[[0]*16,[0]*16,0]]), [])


if __name__ == '__main__':
    unittest.main()
