"""Small differential and mutation checks for the practice reader."""
from collections import Counter
from itertools import product
import unittest
import numpy as np

if __package__:
    from . import practice_check as p
else:
    import practice_check as p
from rollup.source import labels


class PracticeCheck(unittest.TestCase):
    def test_orbits(self):
        for f in p.BIN:
            tree=(f,3,2)
            key,rep=p.representative(tree)
            self.assertEqual(rep,tree if f=='sub' else (f,2,3))
            self.assertEqual(p.orbit(rep),1 if f=='sub' else 2)
        self.assertEqual(p.orbit(('add',1,1)),1)
        self.assertEqual(p.representative(('max',('sum3',0),0))[1],('max',0,('sum3',0)))

    def test_sign_tie(self):
        x=np.concatenate((p.OPEN,p.COMMON,p.dense(37179111,12)))
        y=np.zeros((16,8),dtype=int)
        idx={p.key(y[2:4]):[('sub',j,j) for j in range(6)]}
        bill=Counter()
        self.assertEqual(p.recover(idx,x,y,bill),((('sub',0,0),1),6,6))
        self.assertEqual((bill['signed_fits'],bill['sign_ambiguous']),(12,1))
        with self.assertRaises(ValueError):
            p.recover(idx,np.concatenate((x,x)),y,bill)

    def test_signed_future_independence(self):
        x=np.concatenate((p.OPEN,p.COMMON,p.dense(37179112,28)))
        t=('max3',('sub',2,5))
        y=-p.evaluate(t,x[:16])
        idx={p.key(y[2:4]):[t]}
        calls=[]
        for value in (0,1):
            x[16:]=value
            doc,*_=p.predict(1,idx,x,y,Counter(),{'sub':True})
            calls.append(doc)
        a,b=calls
        for field in ('signs','site','solution','trials','fits'):
            self.assertEqual(a[field],b[field])
        self.assertNotEqual(a['pred'],b['pred'])

    def test_all_nesting(self):
        x=p.dense(37179113,3)
        for outer,inner in product(p.WIN,repeat=2):
            t=(outer,('sub',0,(inner,4)))
            expected=labels(([outer,['sub',0,[inner,4]]],1),x.tolist())
            np.testing.assert_array_equal(p.evaluate(t,x),expected)


if __name__=='__main__':
    unittest.main()
