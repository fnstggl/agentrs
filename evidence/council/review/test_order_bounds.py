"""Independent finite fixtures, without installation, practice or target data."""
from collections import Counter
from fractions import Fraction as F
from itertools import permutations,product
from math import factorial
import unittest
if __package__:
    from . import order_bounds as b, order_frequency as f, tournament_screen as p, appeal_probe as a
else:
    import order_bounds as b, order_frequency as f, tournament_screen as p, appeal_probe as a


class Checks(unittest.TestCase):
    def test_small_profiles(self):
        labels=Counter()
        wins=[Counter(),Counter()]
        options=list(permutations(range(1,5)))
        records=Counter()
        for g in options:
            records[sum(g[i]>max(g[:i]) for i in range(1,4))]+=1
        self.assertEqual([records[i] for i in range(4)],p.record_counts(4))
        for group in product(options,repeat=3):
            ranks=[(0,)+x for x in group]
            beats=b.tournament(ranks)
            u,v,w=map(b.inversion,group)
            labels[(u&v)|(v&w)|(w&u)]+=1
            for flag in (0,1):
                n=sum(b.run([1,2,3,4],beats,flag))
                wins[flag][n]+=1
        self.assertEqual(b.population(4),dict(labels))
        for flag in (0,1):
            self.assertEqual([wins[flag][i] for i in range(4)],p.majority(flag,4))

    def test_sorted_chain(self):
        for t in range(1<<6):
            def beats(i,j):
                lo,hi=sorted((i,j))
                return (t>>((hi-1)*(hi-2)//2+lo-1)&1)==int(i<j)
            w=p.path([1,2,3,4],beats)
            self.assertEqual(b.run(w,beats,False),[1]*3)
        for ranks in ((tuple(range(25)),),b.altered(3,6),b.altered(12,20)):
            relation=b.tournament(ranks)
            for flag,flip in product((False,True),(0,1)):
                y=[[v^flip for v in b.run(w,relation,flag)] for w in p.orders(relation)]
                out=p.decide(y)
                self.assertTrue(out['accept'])
                self.assertEqual(out['appeal'],flag)
                self.assertEqual(out['votes'],16)

    def test_support(self):
        self.assertGreater(b.ambiguity()['log2_lower'],126)
        self.assertEqual(b.probes()['shorter_patterns'],698)
        self.assertEqual(b.automorphisms(24),4822335)

    def test_prices(self):
        direct=sum(sum(F(i,n)**j for j in range(1,25))/n
                   for n in (6,24) for i in range(n))/48
        self.assertEqual(direct,sum(map(b.target_weight,range(24))))
        hist=b.volume(100000)
        self.assertEqual(sum(hist),factorial(24))
        self.assertEqual(hist[0],1)
        for error in (0,50):
            bound,den=b.channel(32,error,error)
            self.assertEqual(F(bound(1),den),F(1 if error else 2**32,b.N))
        for n in range(2,16):
            for n1 in range(1,n):
                for yes,no in product(range(n1+1),range(n-n1+1)):
                    value=(yes*(n1-yes)/n1+no*(n-n1-no)/(n-n1))/n
                    self.assertLessEqual(f.envelope(n1/n,(yes+no)/n),value+1.e-14)

    def test_thresholds(self):
        for v in range(17):
            y=[[0]*8]+[[1]+[0]*7]+[[0]*8 for _ in range(4)]
            for i in range(v):
                y[2+i//4][1+2*(i%4)]=1
            self.assertEqual(a.decide(y)['appeal'],v>=9)
        bad=[[0]*8]*4
        with self.assertRaises(ValueError):
            a.decide(bad)
        self.assertLess(b.mode()['short_Appeal'],.02)


if __name__=='__main__':
    unittest.main()
