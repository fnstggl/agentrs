import unittest
from itertools import product
import numpy as np
if __package__:
    from . import purchase_check as p
else:
    import purchase_check as p


class Test(unittest.TestCase):
    def test_forecasts(self):
        rng = np.random.default_rng(3902)
        words = rng.integers(4096,size=(16,8))
        offers = [[k,rng.permutation(12)[:9].tolist()] for k in p.scan.LAWS[-2:] for _ in range(20)]
        ids = np.array(list(map(p.scan.packed,offers)),np.uint64)
        replies = p.responses(ids,False,words)
        direct = [[sum(v<<i for i,v in enumerate(p.symbols(k,f,x.tolist()))) for x in words]
                  for k,f in offers]
        self.assertTrue(np.array_equal(replies,direct))
        self.assertTrue(np.array_equal(p.histogram(replies),np.stack(
            [np.bincount(v,minlength=256) for v in replies.T])))

    def test_endpoints(self):
        flag = ['flag',[0]]
        self.assertEqual(p.membership(np.array([0],np.uint64),True,flag),[0,0,1,25,120])
        f = ['Concurrent',list(range(9))]
        g = ['Concurrent',[4,5,6,7,0,1,2,3,8]]
        both = np.array([p.scan.packed(f),p.scan.packed(g)],np.uint64)
        self.assertEqual(p.membership(both,False,f)[:3],[0,2,1])
        with self.assertRaises(ValueError):
            p.membership(both[:1],False,f)

    def test_joint_and_bitwise(self):
        # Four equiprobable atoms. Two two-bit words have the same bit
        # marginals but only the second separates all four programs.
        columns = np.array([[0,0],[0,1],[3,2],[3,3]],np.uint8)
        hist = p.histogram(columns)
        for rule in p.METHODS:
            scores,mean,bits = p.scores(hist,rule)
            idx,ties,_ = p.exact(hist,bits,rule)
            self.assertEqual((idx,ties),(1,1) if rule=='ent' else (0,2))
            self.assertEqual(scores.argmax(),idx)

    def test_hold(self):
        for onset,cancel in product((0,1,9,127,255),repeat=2):
            active = False
            seen = 0
            for j in range(8):
                if active:
                    seen |= 1<<j
                if onset>>j&1:
                    active = True
                elif cancel>>j&1:
                    active = False
            self.assertEqual(p.PRIOR[onset,cancel],seen)


if __name__=='__main__':
    unittest.main()
