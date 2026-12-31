"""Directional acquisition proof and adverse synthetic coverage."""
from collections import Counter
import math
import unittest

if __package__:
    from . import rival, rival_examples as cases
else:
    import rival, rival_examples as cases


class Directional(unittest.TestCase):
    def test_third_order(self):
        a,b=rival.SCREEN
        self.assertEqual(b,[0,0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3])
        steps=[a[k:k+4] for k in range(1,25,4)]
        # Check both guard restrictions before counting paths.
        for u in range(4):
            for f in steps:
                self.assertNotEqual(u,f[u])
                for h in steps:
                    self.assertNotEqual(u,h[f[u]])
        paths={(2,3):1}
        for _ in range(9):
            p=Counter()
            for (r,s),n in paths.items():
                for step in steps:
                    p[step[r],step[s]]+=n
            paths=p
        self.assertEqual(sum(paths.values()),6**9)
        self.assertEqual(len(paths),13)
        self.assertEqual(paths[0,1],0)
        entropy=-sum((n/6**9)*math.log2(n/6**9) for n in paths.values())
        self.assertAlmostEqual(entropy,3.53775,5)
        for short in [[],*([i] for i in range(6))]:
            self.assertEqual(cases.respond(0,short,0,rival.SCREEN),[0,1])
        signatures={tuple(cases.respond(0,w,0,rival.SHORT)) for w in rival.SHORTS}
        self.assertEqual(len(signatures),7)

    def test_singletons_and_replay(self):
        word=[0,5,12,14,23,17,1,4,19]
        for mode in (0,1):
            row=cases.fixture(mode,word,3)
            self.assertEqual(row['work']['count'],1)
            self.assertEqual(row['work']['moves'],32*53)
        def order(x):
            return cases.respond(1,word,3,x)
        d=rival.buyer(order)
        again=rival.buyer(order)
        self.assertEqual(cases.canonical(d),cases.canonical(again))

    def test_short(self):
        for letter in range(6):
            s=cases.fixture(0,[letter],letter%4)
            self.assertTrue(s['work']['short'] and s['work']['complete'])

    def test_unresolved_order(self):
        # Deliberate repeated observations leave both laws and every backup free.
        x=rival.OPEN+[rival.SCREEN]*14
        y=[cases.respond(1,[0]*9,2,p) for p in x]
        predicted,stat=rival.solve(x,y)
        self.assertTrue(stat['complete'])
        self.assertFalse(stat['full_bank'])
        self.assertEqual(stat['primary'],1)
        self.assertEqual(stat['count'],stat['stored']*2*5**9)
        self.assertGreater(stat['stored'],100000)
        self.assertEqual(cases.respond(*predicted,2,rival.SCREEN),y[-1])
        x[3]=rival.SHORT
        with self.assertRaises(ValueError):
            rival.solve(x,y)


if __name__=='__main__':
    unittest.main()
