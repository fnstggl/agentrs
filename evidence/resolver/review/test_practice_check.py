from copy import deepcopy
from itertools import product
from random import Random
import json
import unittest
import numpy as np
if __package__:
    from . import practice_check as p
else:
    import practice_check as p


class PracticeAudit(unittest.TestCase):
    def test_quotient(self):
        observed=json.loads((p.ROOT/'learning.json').read_text())['catalog']
        p.verify_catalog(observed)
        changed=deepcopy(observed)
        changed['witnesses'][-1][-1].append(0)
        with self.assertRaises(ValueError):
            p.verify_catalog(changed)
        changed=deepcopy(observed)
        changed['classes'][0][1].append(17)
        with self.assertRaises(ValueError):
            p.verify_catalog(changed)
        self.assertEqual(len(p.quotient(1)),4)

    def test_simultaneous(self):
        for r in range(64):
            for w in ([0,1],[1,2,1],[2,3,1,1,2]):
                self.assertEqual(p.answer(r,3,w),p.answer(r^2,3,w))
                self.assertEqual(p.answer(r,3,w),p.answer(r,3,[18]+list(w)+[19]))
        self.assertEqual(p.answer(17,3,[1]),0)
        self.assertEqual(p.answer(17,3,[0,1]),1)

    def test_factorization(self):
        words=p.orders()
        columns=p.predict(words,p.terms(7,2))
        reply=p.prices(0,17,words)[1]
        oriented=[v^reply[0] for v in reply]
        _,marg=p.integrate(words,columns,[oriented]*8,32)
        pattern=columns.T.reshape(12,21,32)
        for index,row in enumerate(pattern):
            sums=np.zeros(21)
            for a,b in product(range(21),repeat=2):
                u=(row[a]==oriented).astype(int)+(row[b]==oriented).astype(int)
                sums[a]+=np.prod(u,dtype=np.int64)
            np.testing.assert_array_equal(marg[0,index,1],sums/(21**2*2**32))

    def test_cold(self):
        x=np.random.default_rng(57119).random((100,25))
        warm=p.optimize(x)
        cold=p.optimize(x[:0])
        self.assertEqual(cold[1],0.)
        np.testing.assert_array_equal(cold[0],np.full((33,25),.04))
        self.assertGreater(abs(warm[0][-1]-.04).max(),.001)
        a=p.optimize(x[:48])[0]
        x[48:]=0
        np.testing.assert_array_equal(a,p.optimize(x[:48])[0])


if __name__=='__main__':
    unittest.main()
