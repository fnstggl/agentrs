import unittest
from lab.coordinate_value import *
from lab.coordinates import fit


class Value(unittest.TestCase):
    def test_shared(self):
        # One partition. Querying a new leaf fixes every state in it.
        codes=np.array([[0,0,1,1]])
        rows=[(0,0)]
        m,q,_=values(codes,rows,'live')
        self.assertEqual(list(q),[.75,.75,1.,1.])
        self.assertEqual(list(values(codes,rows,'cut')[1]),[.75]*4)

    def test_expected(self):
        # Exhaust all label tables on these supports and future refits.
        from itertools import product
        X=np.array(list(product((0,1),repeat=3)))
        ids,codes=family([X])
        rows=[(0,1),(1,0),(2,0)]
        m,q,orders=values(codes,rows,'live')
        support=[]
        for (_,use),c in zip(ids,codes):
            for table in product((0,1),repeat=1<<len(use)):
                if all(table[c[i]]==y for i,y in rows):
                    support.append((np.array(table)[c],2.**-len(table)))
        for i in range(3,8):
            exact=0.
            for y,w in support:
                after=rows+[(i,int(y[i]))]
                b,u=pick([X],after)
                self.assertEqual((b,u),ids[orders[y[i],i]])
                pred=np.array(fit(X,u,after))[codes[orders[y[i],i]]]
                exact+=w*(pred==y).mean()
            self.assertAlmostEqual(exact/sum(w for y,w in support),q[i])
