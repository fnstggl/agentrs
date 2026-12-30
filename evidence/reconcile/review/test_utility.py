"""Independent synthetic checks of the forced-exchange reader."""
from collections import Counter
from itertools import product
import math
import unittest

import numpy as np
from lab.link_value import trials
from reconcile.source import port
if __package__:
    from . import utility as u
else:
    import utility as u


class Utility(unittest.TestCase):
    def test_replayed_port(self):
        for i in range(78108,78116):
            spec,code=u.device(i)
            group=7_001_377+i
            x,ask,lock=port((*spec,code),group)
            for j in range(32):ask(j)
            actual,y=u.pool(spec,code,group,32)
            self.assertEqual(actual.tolist(),np.asarray(x).tolist())
            self.assertEqual(y,[list(t) for t in lock])

    def test_mass_zero(self):
        # The deployed unmodified matcher uses a different integer scale.
        # Enumerate every histogram of hits by observed level.
        for c,(weight,cut) in zip(u.LEVEL,[([1]*4,5),([6,5,6,8],26),([21,15,12,10],56)]):
            w=[round(400*math.log(1+24/int(v))) for v in c]
            for count in product(range(10),repeat=4):
                if sum(count)>9:continue
                raw=math.prod((2*int(v)+48)**n for v,n in zip(c,count))*2**(9-sum(count))
                base=math.prod((5*int(v))**n for v,n in zip(c,count))*5**(9-sum(count))
                self.assertEqual(sum(x*y for x,y in zip(w,count))>=u.CUT,raw>=base)
                self.assertEqual(sum(x*y for x,y in zip(weight,count))>=cut,raw>=base)

    def test_ranking_limit(self):
        x=np.zeros((48,4,9),int)
        x[1]=3
        paid=[[j,j%2] for j in range(16)]
        for law in u.LAWS:
            total=36 if law=="direct" else 108
            bill=Counter()
            pivot=(law,u.IDENTITY,[] if law=="direct" else u.IDENTITY)
            n,ranked=u.offers(pivot,x,paid,bill)
            self.assertEqual([entry["id"] for entry in ranked],list(range(6)))
            self.assertEqual([n,bill["positive_omitted"]],[total,total-6])

    def test_credit_and_corruption(self):
        rng=np.random.default_rng(7906107)
        x=rng.integers(4,size=(480,4,9))
        y=rng.integers(2,size=480)
        for law in u.LAWS:
            pivot=(law,u.IDENTITY,[] if law=="direct" else u.IDENTITY[::-1])
            for j in ([10] if law=="direct" else [1,38,100]):
                d,_=u.decision(pivot,j,x)
                np.testing.assert_array_equal(d,trials(pivot,j,x))
                def reward(labels):
                    correct=[int((row==labels).sum()) for row in d]
                    return [a-correct[0] for a in correct]
                actual=dict(prediction=u.digest(np.packbits(d).tobytes()),
                            disagreement=[int((z!=d[0]).sum()) for z in d],
                            net=reward(y),shifted=reward(np.roll(y,1)))
                u.returns(actual,d,y,0)
                u.returns(actual,d,y,1)
                with self.assertRaises(ValueError):
                    u.returns(dict(actual,prediction="bad"),d,y,0)
                actual["shifted"][12]+=1
                with self.assertRaises(ValueError):
                    u.returns(actual,d,y,0)


if __name__=="__main__":
    unittest.main()
