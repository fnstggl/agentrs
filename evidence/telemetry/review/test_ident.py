"""No installation data. Structural and numeric challenge cases."""
import unittest
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
if __package__:
    from . import ident as a, filter_policy as p
else:
    import ident as a, filter_policy as p


def oracle(graph,posted,flip,w):
    retained=set()
    endpoints=[{i for i in range(16) if e>>i&1} for e in graph]
    bits=[]
    for x in w:
        fresh={i for i in range(16) if x>>i&1}
        signal=any(edge<=fresh^retained for edge in endpoints)
        if signal or not posted:
            retained=fresh
        bits.append(int(signal)^flip)
    return bits


class Probes(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(a.reduced(),dict(graphs=120,one_frame=120,two_frame=240,
                                           verifier_crosses=28800))
        for e in a.PAIRS:
            for posted in (False,True):
                self.assertEqual(a.signal([e],a.mode_word(e),posted),[0]+[int(not posted)]*7)

    def test_covering(self):
        triples=a.partition()[:35]
        worst=[x+y for x,y,z in triples[:16]]
        for graph in ([3],[a.PAIRS[-1]],worst,a.PAIRS[:16],a.PAIRS[::7][:16]):
            for posted,flip in product((False,True),range(2)):
                def ask(w):
                    self.assertTrue(len(w)==8 and all(0<=v<65536 for v in w))
                    return oracle(graph,posted,flip,w)
                h,mode,sign,cost=a.decode(ask)
                self.assertEqual((h,mode,sign),(sorted(graph),posted,flip))
                self.assertLessEqual(cost,28)
                if not posted:
                    h,mode,sign,cost=a.decode(ask,True)
                    self.assertEqual((h,mode,sign),(sorted(graph),posted,flip))
                    self.assertLessEqual(cost,15)

    def test_all_one_swaps(self):
        H=a.PAIRS[:16]
        words=a.scan(H)
        self.assertEqual(len(words),3)
        for posted in (False,True):
            self.assertTrue(all(all(oracle(H,posted,0,w)) for w in words[:2]))
            for i,j in product(range(16),a.PAIRS[16:]):
                graph=list(H)
                graph[i]=j
                answers=[v for w in words[:2] for v in a.signal(graph,w,posted)]
                self.assertEqual(answers.index(0),i)
                data=[a.signal(graph,w,posted) for w in p.probes(H)]
                self.assertTrue(p.decide(H,data)['accepted'])

    def test_filter(self):
        H=a.PAIRS[4:20]
        words=p.probes(H)
        self.assertEqual(words,p.probes(reversed(H)))
        self.assertEqual(words[:2],[[0]*8,[65535,0]*4])
        for posted,flip in product((False,True),range(2)):
            y=[oracle(H,posted,flip,w) for w in words]
            out=p.decide(H,y)
            self.assertEqual((out['accepted'],out['flip'],out['votes']),(True,flip,24))
            self.assertEqual(out['mode'],'Posted' if posted else 'Adjacent')
        for n in range(17):
            errors=[1]*n+[0]*(16-n)
            first=[errors[:8],[1-b for b in errors[8:]]]
            out=p.decide(H,first+[[0]*8]*4)
            self.assertEqual((out['flip'],out['anchor_errors']),(int(n>8),min(n,16-n)))
        for n,j in product(range(25),range(8)):
            labels=[1]*n+[0]*(24-n)
            y=[[0]*8,[1]*8]+[labels[t:t+8] for t in (0,8,16)]+[[1]+[1]*j+[0]*(7-j)]
            out=p.decide(H,y)
            self.assertEqual((out['accepted'],out['mode']=='Adjacent'),(n>=15,j>=4))
        for bad in ([],[3]*16,H[:15],list(H[:15])+[5.0],list(H[:15])+[7]):
            with self.assertRaises(ValueError):
                p.probes(bad)
        with self.assertRaises(ValueError):
            p.decide(H,[[0]*8]*5)

    def test_bounds(self):
        self.assertEqual(sum(a.mix().values()),1)
        self.assertAlmostEqual(a.disclosure()['mean_missing'],52/15)
        self.assertAlmostEqual(a.disclosure()['exact_guess'],comb(116,12)/a.N)
        self.assertEqual(a.success(32,F(0),0),F(1<<32,a.N))
        self.assertEqual(a.success(32,F(1,2),1),F(a.ball(1),a.N))
        for k in range(2,11):
            self.assertEqual(sum(a.extension(k).values()),comb(119,16))
            self.assertLessEqual(a.loss(k,F(8)),F(8,120))
        self.assertEqual(a.loss(2,F(8)),F(8,120))
        for f,m in a.PRICES:
            t=F(min(f,m),100-abs(f-m))
            lo=(F(f,100)*(1-t)-F(100-m,100)*t)/(1-2*t)
            hi=(F(100-m,100)*(1-t)-F(f,100)*t)/(1-2*t)
            self.assertTrue(0<=lo<=hi<=1)
            self.assertEqual(lo*(1-t)+hi*t,F(f,100))
            self.assertEqual(hi*(1-t)+lo*t,F(100-m,100))
        self.assertTrue(a.guard_prices()['near_accept_lower']>.999)
        self.assertTrue(a.guard_prices()['far_accept']<.00032)

    def test_indistinguishability_bound(self):
        d=a.witness()
        self.assertEqual(d['max_distinguished'],20)
        self.assertAlmostEqual(d['conditional_bayes_error'],7/270)
        self.assertGreater(d['separation'][0],.025)
        for z in range(-32,33):
            self.assertLessEqual(F(1+8*(z+2),81),F(9)**z)


if __name__=='__main__':
    unittest.main()
