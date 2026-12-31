"""Independent short exhaustive distances and calibration fixtures."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from random import Random
import unittest

if __package__:
    from . import align_proof as ap, micro_align as micro, noisy_ceiling as noisy
else:
    import align_proof as ap, micro_align as micro, noisy_ceiling as noisy


def edit(x,y):
    if not x or not y:
        return len(x)+len(y)
    return min(1+edit(x[1:],y),1+edit(x,y[1:]),(x[0]!=y[0])+edit(x[1:],y[1:]))


class Check(unittest.TestCase):
    def test_dynamic_program(self):
        for pairs in product(((0,1),(0,2),(1,2)),repeat=2):
            words=list(product(*pairs))
            for x in product(range(3),repeat=3):
                d=min(edit(x[j:],w) for j in range(4) for w in words)
                self.assertEqual(noisy.score(x,pairs,1)[-1],2-d)
                k=int(any(u in pair for u in x for pair in pairs))
                if any((x[i],x[j]) in words for i,j in ((0,1),(0,2),(1,2))):
                    k=2
                self.assertEqual(noisy.score(x,pairs,0)[-1],k)

    def test_comparison_sort(self):
        r=Random(1669827432)
        refs=[((2,3),)*8,((8,9),)*8,*ap.difficult()]
        refs.extend(tuple(tuple(sorted(r.sample(range(10),2))) for _ in range(8)) for _ in range(96))
        for ref,mode,sign in product(refs,(0,1),(-1,1)):
            def ask(w):
                self.assertEqual(len(w),12)
                return [sign*z for z in noisy.score(w,ref,mode)]
            a,b,c,orders=ap.calibrate(ask)
            self.assertEqual((a,b,c),(ref,mode,sign))
            self.assertEqual(orders[:2],[[0]*12,[1]*12])
            self.assertLessEqual(len(orders),59)

    def test_tight_witness(self):
        for mode in (0,1):
            A,B=ap.difficult()
            # The 7 rejected inputs all have the same effect.
            for word in product((0,2,3,4),repeat=7):
                self.assertEqual(noisy.score(word,A,mode),noisy.score(word,B,mode))
            self.assertNotEqual(noisy.score([2]*8,A,mode),noisy.score([2]*8,B,mode))
            result=ap.pair_count(mode)
            self.assertEqual(sum(result['free_word_h']),10**12)
            self.assertLess(result['32']['uniform_exact_error'],result['16']['uniform_exact_error'])
        s=((2,3),)*8
        for word in product((0,2),repeat=8):
            self.assertEqual(noisy.score(word,s,0),noisy.score(word,s,1))
        self.assertNotEqual(noisy.score([2]*8+[4],s,0),noisy.score([2]*8+[4],s,1))

    def test_binary_overlap(self):
        for h in range(5):
            a,b=Counter(),Counter()
            for t in product((-1,0,1),repeat=h):
                a[t]=1<<t.count(0)
                b[tuple(z+1 for z in t)]=a[t]
            self.assertEqual(ap.binary_error(h),F(sum((a&b).values()),2*4**h))

    def test_tiny(self):
        tiny=micro.report()
        self.assertEqual(tiny['distinct'],36)
        self.assertGreater(tiny['exact']['adaptive'],tiny['exact']['best_fixed'])
        self.assertGreater(tiny['tick']['adaptive'],tiny['tick']['best_fixed'])
        self.assertNotEqual(tiny['exact']['fixed_word'],tiny['tick']['fixed_word'])


if __name__=='__main__':
    unittest.main()
