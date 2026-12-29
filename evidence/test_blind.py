import unittest
from itertools import combinations
from lab.attain import Adaptive,upper
from lab.blind import schedule,OptimalBlind
from lab.deploy import Challenge
from lab.worlds.pairs import twins,unknown
from lab.run import episode
from lab.panel import fast
from lab.oracle import support


class Blind(unittest.TestCase):
    def test_population(self):
        ss=list(unknown(11))
        samples=twins(11,hidden=False)
        # Enumerate the whole balanced population of drivers and bindings.
        # Use one pair for each of the 15 possible button sets.
        domain=support(samples)
        keys={}
        for w in ss:
            key=tuple(j for j in range(6) if w.base^w.movement[1<<j] in domain)
            keys.setdefault((key,w.laws[w.goal]),w)
        self.assertEqual(len(keys),30)
        for cap in (1,2,4,8,16):
            seq=set()
            def score(w):
                r=episode(Challenge(w,domain,cap),OptimalBlind(),scorer=fast)
                seq.add(tuple(q['prediction'] for q in r['log']))
                return r['quality']-r['cost']/1000
            mean=sum(map(score,keys.values()))/30
            direct=sum(map(score,samples))/2
            self.assertEqual(len(seq),1)
            self.assertAlmostEqual((direct+mean)/2,schedule(cap)[0])
            def live(w):
                r=episode(Challenge(w,domain,cap),Adaptive(),scorer=fast)
                return r['quality']-r['cost']/1000
            adaptive=sum(map(live,keys.values()))/30
            self.assertAlmostEqual(adaptive,upper(cap,0.)[1])
            self.assertAlmostEqual(sum(map(live,samples))/2,upper(cap,1.)[1])
        self.assertEqual(schedule(16,(5,520,20))[1],())
