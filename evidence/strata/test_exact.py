"""Constraint fixtures independent of the pilot and learned estimators."""
from collections import Counter
from itertools import product
from random import Random
import unittest

if __package__:
    from . import exact as e
else:
    import exact as e


def score(program,word):
    a,b,run = program
    count = old = 0
    for token in word:
        x,y = divmod(token,12)
        hit = token!=192 and min(abs(a[x]-y),abs(b[x]-y))<=1
        count += int(hit and (not run or not old))
        old = hit
    return count


def isolated(i,levels):
    parts = [v for y in levels for v in (12*i+y,192)]
    return parts+[192]*(32-len(parts))


def anchored(mode):
    # Force 12 columns by observing all six possible hits. Four interior
    # columns are free. A doubled site separates dose and recovery.
    a,b = [2]*16,[9]*16
    a[4:8],b[4:8] = [3,3,2,3],[8,9,9,8]
    fixed = [isolated(i,(1,2,3,8,9,10)) for i in range(16) if not 4<=i<=7]
    fixed.append([1]*32)
    rng = Random(327475+mode)
    for j in range(4):
        fixed.append([rng.randrange(48,96) if t%5 else 192 for t in range(32)])
    return [[w,score((a,b,mode),w)] for w in fixed]


def walks(start):
    for steps in product((-1,0,1),repeat=4):
        values = [start]
        for move in steps:
            values.append(values[-1]+move)
        if abs(values[-1]-start)<=1:
            yield [start]*4+values[1:]+[start]*8


def exact_agreement(n,m,c,dose_a,dose_b):
    # Ordinary integer DP by previous pair of bits and response difference.
    obs = [(0,0,192-n-m+c),(0,1,m-c),(1,0,n-c),(1,1,c)]
    current = Counter({(0,0,0):1})
    for k in range(48):
        nxt = Counter()
        for (u,v,delta),amount in current.items():
            for x,y,num in obs:
                diff = (x and not (dose_a and u))-(y and not (dose_b and v))
                nxt[x,y,delta+diff] += num*amount
        current = nxt
    return sum(t for (a,b,d),t in current.items() if d==0)


class TestInversion(unittest.TestCase):
    def test_exhaustive_intervals(self):
        for mode in (0,1):
            rows = anchored(mode)
            expected = set()
            for a,b in product(walks(2),walks(9)):
                graph = [a,b,mode]
                if all(score(graph,w)==y for w,y in rows[13:]):
                    expected.add(e.masks(graph))
            self.assertTrue(expected)
            for reverse in (False,True):
                result,stats = e.native(rows,mode,2_000_000,1024,reverse)
                self.assertFalse(stats["stop"])
                self.assertEqual(result,expected)
            self.assertFalse(e.native(rows,1-mode,500_000,64)[0])

    def test_hidden_and_prior(self):
        rows = []
        for i in range(16):
            rows.extend([[isolated(i,[0,1,2]),3],[isolated(i,range(3,12)),0]])
        chosen,stats = e.solve(rows)
        self.assertTrue(stats["complete"])
        self.assertEqual(stats["by_mode"],[1,1])
        self.assertTrue(all(score(chosen,w)==y for w,y in rows))
        # For this material the possible ordered latent pairs are (0,1),
        # (1,0) and (1,1). Count all nine proposal pairs at every step.
        mass = Counter({(0,1):1,(1,0):1,(1,1):1})
        for t in range(15):
            nxt = Counter()
            for (a,b),n in mass.items():
                for u,v in product((-1,0,1),repeat=2):
                    label = (max(0,a+u),max(0,b+v))
                    if label in mass:
                        nxt[label] += n
            mass = nxt
        self.assertEqual(stats["weights"],[sum(mass.values())]*2)

    def test_caps_and_missing(self):
        row = [[[192]*32,0]]
        a,info = e.solve(row,trials=1,reverse=0,units=0)
        self.assertIsNone(a)
        self.assertFalse(info["complete"])
        _,info = e.solve(row,cap=2,units=0)
        self.assertEqual(info["by_mode"],[2,2])
        self.assertFalse(info["complete"])
        none,info = e.solve([[[192]*32,1]])
        self.assertIsNone(none)
        self.assertTrue(info["complete"])
        for invalid in ([],[[[0]*31,0]],[[[193]*32,0]],[[[0]*32,True]]):
            with self.assertRaises(ValueError):
                e.solve(invalid)

    def test_unobserved_site(self):
        for i,j in product(range(16),range(12)):
            k = j if j<=8 else 11-j
            lo,hi = k+1,k+3
            reflect = lambda u: u if j<=8 else 11-u
            first = [[reflect(lo)]*16,[reflect(hi)]*16,0]
            other = [first[0].copy(),first[1].copy(),0]
            other[0][i] = reflect(lo+1)
            delta = [a^b for a,b in zip(e.masks(first),e.masks(other))]
            self.assertEqual(delta,[1<<j if x==i else 0 for x in range(16)])
            for mode in (0,1):
                first[2] = other[2] = mode
                q = [12*i+j]*48
                self.assertNotEqual(score(first,q),score(other,q))

    def test_counts(self):
        for m,n in product((0,1),repeat=2):
            params = (72,81,27,m,n)
            self.assertEqual(e.exact_hits(*params),exact_agreement(*params))
        self.assertEqual(e.exact_hits(72,72,72,1,1),192**48)

    def test_boolean(self):
        try:
            e.z3_api()
        except OSError:
            self.skipTest("optional libz3 missing")
        for mode in (0,1):
            rows = anchored(mode)
            witness,stats = e.boolean(rows,mode,2_000_000)
            self.assertEqual(stats["status"],"sat")
            self.assertTrue(all(e.reply(witness,mode,q)==y for q,y in rows))
            _,stats = e.boolean(rows,1-mode,2_000_000)
            self.assertEqual(stats["status"],"unsat")
            _,stats = e.boolean(rows,mode,1)
            self.assertEqual(stats["status"],"unknown")


if __name__=="__main__":
    unittest.main()
