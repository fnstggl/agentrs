import unittest
from itertools import product
import numpy as np
from lab.stream_library import solve,_bank,CANDIDATES

BASE = {'graph':[[1,0,2,0],[1,0,1,1],[1,2,0,2]],'labels':[1,2,3]}


def trace(g,labels,w):
    state=0
    out=[labels[0]]
    for a in w:
        state=g[state][a]
        out.append(labels[state])
    return out


class Library(unittest.TestCase):
    def test_full_bank(self):
        t,n,c=_bank(BASE)
        self.assertEqual(len(t),17525)
        self.assertTrue(((t>=0)&(t<n[:,None,None])).all())
        self.assertEqual(len({x.tobytes() for x in t[:25]}),25)
        self.assertTrue((np.sum(t[1:25,:3]!=t[0,:3],axis=(1,2))==1).all())
        self.assertTrue((n[25:]>=4).all())
        self.assertTrue((c[25:]>1).all())

    def test_training(self):
        g=BASE['graph']
        for h,y in [(g,[2,3,1]),
                    ([[1,0,2,3],[1,0,1,1],[1,2,0,4],[0]*4,[2]*4],[1,2,3,1,3]),
                    ([[1,0,2,3],[1,0,1,4],[1,2,0,2],[3,0,3,3],[4,1,4,4]],[1,2,3,3,3]),
                    ([[1,0,2,0],[1,0,1,1],[1,2,0,1]],[1,2,3])]:
            records=[(w,trace(h,y,w)) for w in product(range(4),repeat=4)]
            chosen,bill=solve(BASE,records)
            self.assertEqual(bill['misses'],0)
            self.assertEqual(bill['attempted'],CANDIDATES)
            self.assertEqual(chosen,h)
            self.assertEqual(bill['traversals'],340*CANDIDATES)

    def test_multiplicity(self):
        g,bill=solve(BASE,[([1],[1,1])]*2+[([1],[3,3])])
        self.assertEqual(g,BASE['graph'])
        self.assertEqual(bill['misses'],2)
        self.assertRaises(ValueError,solve,BASE,[])
        self.assertRaises(ValueError,solve,BASE,[([0],[1])])


if __name__=='__main__':
    unittest.main()
