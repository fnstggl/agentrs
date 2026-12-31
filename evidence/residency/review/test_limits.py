"""Independent small fixtures for behavioral claims. Run with unittest."""
from collections import Counter
from fractions import Fraction
from itertools import product
from random import Random
import unittest
if __package__:
    from . import limits as c,orbits,quality
else:
    import limits as c,orbits,quality


class Residency(unittest.TestCase):
    def test_interval(self):
        r=Random(1437221079)
        for rec in (False,True):
            for _ in range(512):
                x=[r.randrange(6) for _ in range(16)]
                s=[r.randint(4,8) for _ in range(6)]
                lines=[c.trace(x,s,k,rec) for k in (16,17,18)]
                for y in lines:
                    z=list(y)
                    z[r.randrange(len(z))]^=1
                    for reply in (y,tuple(z)):
                        expect=tuple(i for i,v in enumerate(lines,16) if v==reply)
                        self.assertEqual(c.capacities(x,reply,s,rec),expect)
            # A miss on a triple of total 17 and a hit on one of
            # total 18 are individually possible but jointly impossible.
            word=(0,1,2,0,3,4,5,3)
            y=(0,0,0,0,0,0,0,1)
            s=(5,6,6,6,6,6)
            self.assertEqual(c.capacities(word,y,s,rec),())
            self.assertEqual(c.capacities(word[:4],y[:4],s,rec),(16,))
            self.assertEqual(c.capacities(word[4:],y[4:],s,rec),(18,))

    def test_small_profiles(self):
        for n in range(3,7):
            all_labels=Counter(c.signature(s) for s in product(range(4,9),repeat=n))
            result=orbits.census(n)
            self.assertEqual(result['behavior_classes'],len(all_labels))
            self.assertEqual(result['size_histogram'],Counter(all_labels.values()))

    def test_equivalence(self):
        # A first return isolates each threshold, even when the
        # other subsets are indistinguishable.
        a=(4,)*20
        b=(5,)+a[1:]
        self.assertNotEqual(c.signature(a),c.signature(b))
        for rec in (False,True):
            for k in (16,17,18):
                for x in product(range(4),repeat=4):
                    self.assertEqual(c.trace(x,a,k,rec),c.trace(x,b,k,rec))
            self.assertNotEqual(c.trace((0,1,2,3,0),a,16,rec),
                                c.trace((0,1,2,3,0),b,16,rec))
        self.assertEqual(c.signature((7,)*20),c.signature((8,)*20))

    def test_separators(self):
        info=c.timing()
        self.assertEqual([len(a['uniform_size_survivors'])
                          for a in info['search'].values()],[0,2])
        for k,s in ((2,8),(3,5),(4,4)):
            w=tuple(range(k))+(0,k,0)
            self.assertNotEqual(c.trace(w,[s]*5,16,True),
                                c.trace(w,[s]*5,16,False))

    def test_trace_count(self):
        bounds=c.trace_limit()['by_remaining_ticks']
        self.assertEqual(bounds[-1],227)
        r=Random(17860117)
        for recent in (True,False):
            for n in (4,5,6,8,16):
                x=[r.randrange(4) for _ in range(n)]
                a={c.trace(x,s,k,recent) for s in product(range(4,9),repeat=4)
                   for k in (16,17,18)}
                self.assertLessEqual(len(a),bounds[n-3])

    def test_rank(self):
        # Retain full histories, enumerating by first occurrence.
        states={():1}
        tally=[0,0]
        for t in range(7):
            states2={}
            tally=[v*1200 for v in tally]
            for x,n in states.items():
                m=len(set(x))
                order=list(dict.fromkeys(reversed(x)))
                for i in range(m+1):
                    w=(60-7*min(6,t))*(20-m if i==m else 1)+140*x[-6:].count(i)
                    states2[x+(i,)]=n*w
                    rank=order.index(i)+1 if i<m else 0
                    if rank in (3,4):
                        tally[rank-3]+=n*w
            states=states2
            expected=tuple(Fraction(i,(t+1)*1200**(t+1)) for i in tally)
            self.assertEqual(expected,quality.rank_distribution(t+1))

    def test_arrival_scorer(self):
        r=Random(102337318)
        for _ in range(100):
            w=quality.fresh_session(r)
            s=[r.randint(4,8) for _ in range(20)]
            def forecasts(a):
                lines=[c.trace(w,a,k,False) for k in (16,17,18)]
                return [sum(bits) for bits in zip(*lines)]
            e=sum(abs(i-j) for i,j in zip(forecasts(s),forecasts([6]*20)))
            self.assertEqual(e,quality.average_error(w,s))


if __name__=='__main__':
    unittest.main()
