from lab.merge_transducer import learn,compile_table,predict,Program
from lab.constrained_merge import compact
from itertools import product
import unittest

class Merger(unittest.TestCase):
    def test_exhaustive(self):
        # All 256 deterministic two-state transducers on a binary alphabet.
        # All observed words up to length four and exact extension to six.
        for cells in product(range(4),repeat=4):
            rows=[[divmod(cells[a+2*s],2) for a in range(2)] for s in range(2)]
            traces=[(x,predict(rows,x)) for x in product(range(2),repeat=4)]
            for f in (compact,learn):
                m,w=f(traces,2)
                p=Program.load(compile_table(m))
                for x in product(range(2),repeat=6):
                    self.assertEqual(p.run(x),predict(rows,x))
    def test_capped(self):
        z,w=compact([([0,0],[0,1])],2,limit=1)
        self.assertIsNone(z)
        self.assertTrue(w['censored'])
    def test_certificates(self):
        from residuals.uniqueness import identify
        machines=[[[divmod(cells[a+2*s],2) for a in range(2)] for s in range(2)] for cells in product(range(4),repeat=4)]
        machines += [[[(i,0),(j,0)]] for i,j in product(range(2),repeat=2)]
        for words in (((0,0),(1,1)),((0,1,0),(1,0,0)),tuple(product(range(2),repeat=3))):
            possible={}
            for m in machines:
                labels=tuple(tuple(predict(m,x)) for x in words)
                key=(len(m),labels)
                possible.setdefault(key,set()).add(tuple(tuple(predict(m,x)) for x in product(range(2),repeat=4)))
            for obs in set(label for _,label in possible):
                n=1 if (1,obs) in possible else 2
                s=identify([(x,list(y)) for x,y in zip(words,obs)],2)
                self.assertEqual(s['st'],n)
                self.assertEqual(s['closed'],len(possible[n,obs])==1)
                self.assertEqual(bool(s['alt']),not s['closed'])
