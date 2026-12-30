"""Synthetic adversarial checks for the beam, objectives and row interface."""
import unittest

if __package__:
    from . import beam_check as audit
else:
    import beam_check as audit

import numpy as np
import torch
from lab import future_fit as fit, future_pairs
ref = audit.ref


class TestAssignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows = [([0],1),([1],1),([0,0],0),([0,1],0),([1,0],0)]
        cls.f = np.arange(30).reshape(5,6)/30
        cls.p = np.full((5,5),.75)
        cls.mask = ref.compatible(2,cls.rows)

    def test_filtering(self):
        p,b = audit.coefficients(2,self.rows,self.f,self.p)
        self.assertEqual(b[0,0],0.)
        self.assertEqual(b[0,1],0.)
        self.assertEqual(b[1,0],0.)
        self.assertAlmostEqual(b[0,2],(2*self.f[0,2]-1)/27)
        self.assertFalse(self.mask[2,0])
        self.assertEqual(np.count_nonzero(p), int(np.tril(self.mask,-1).sum()))
        x,y = self.f.copy(),self.p.copy()
        x[0,:2] = 1.-x[0,:2]
        x[1,0] = 1.-x[1,0]
        y[~np.tril(self.mask,-1)] = .123
        a,z = audit.coefficients(2,self.rows,x,y)
        np.testing.assert_array_equal(a,p)
        np.testing.assert_array_equal(z,b)
        for name in ("future","pair"):
            left,right = fit.costs(2,self.rows,self.f,self.p,self.mask,name)
            np.testing.assert_array_equal(left,0. if name=="future" else p)
            np.testing.assert_array_equal(right,0. if name=="pair" else b)

    def test_prefix_only(self):
        # Later outcomes do not participate in a prefix's novelty mask.
        original = self.rows[:2]
        x = audit.coefficients(2,original,self.f[:2],self.p[:2,:2])
        pool,s,stats = fit.generate(2,original,x,3,4)
        for response in (0,1):
            late = original+[([0,0],response)]
            coeff = audit.coefficients(2,late,self.f[:3],self.p[:3,:3])
            self.assertEqual(coeff[1][0,0],0.)
            self.assertNotEqual(x[1][0,0],0.)
            fit.generate(2,late,coeff,3,4)
            again = fit.generate(2,original,x,3,4)
            self.assertEqual((pool,stats),(again[0],again[2]))
            np.testing.assert_array_equal(s,again[1])

    def test_stable_tie_and_complete(self):
        report,ops,values = audit.basic(2,[([0],0)],.5,width=512,brute=True)
        self.assertGreater(report["work"]["full"],1)
        self.assertEqual(ops[0],[0,0])
        self.assertEqual([len(op) for op in ops],sorted(len(op) for op in ops))
        np.testing.assert_array_equal(values,0.)

    def test_budget_and_priority(self):
        results = audit.adversarial()
        self.assertGreater(results["narrow"]["work"]["pruned"],0)
        self.assertEqual(results["contradiction"]["work"]["pruned"],0)
        # One terminal obligation outranks 63 other blocking requests.
        rows = [([0,0],0)]*63+[([1],1)]
        audit.basic(2,rows,.625,s=2,width=1,alt=True)

    def test_floating_tie(self):
        case = audit.numerical()
        self.assertLess(case["native"][1],case["native"][0])
        self.assertEqual(case["numerator"],[14,14])

    def test_symmetries(self):
        audit.symmetry()
        # No training weights. First occurrence naming preserves a raw
        # permutation of the alphabet when all symbols are present.
        with torch.random.fork_rng():
            torch.manual_seed(87345)
            net = future_pairs.PairNet(a=2).eval()
        rows = [([1,0,0],1),([0,1],0),([1],1)]
        swapped = [([1-x for x in w],y) for w,y in rows]
        flipped = [(w,1-y) for w,y in rows]
        y,p,m = future_pairs.forecast(net,rows)
        f,g,h = future_pairs.forecast(net,swapped)
        ix = [ref.tails(2).index(tuple(1-t for t in q)) for q in ref.tails(2)]
        np.testing.assert_array_equal(y,f[:,ix])
        np.testing.assert_array_equal(p,g)
        np.testing.assert_array_equal(m,h)
        f,g,h = future_pairs.forecast(net,flipped)
        np.testing.assert_allclose(y,1.-f,atol=1e-7,rtol=0)
        np.testing.assert_array_equal(p,g)
        np.testing.assert_array_equal(m,h)

    def test_type_and_limits(self):
        good = ([0],0)
        p,b = np.zeros((1,1)),np.zeros((1,6))
        for rows in ([], [good]*65, [([0]*33,0)], [([],0)], [([1],True)],
                     [([False],0)], [([.1],1)], [([2],0)], [([-1],0)]):
            with self.assertRaises(ValueError):
                fit.generate(2,rows,(p,b))
        for kwargs in ({"states":0},{"states":9},{"states":True},{"width":0},
                       {"width":513},{"width":True},{"alternate":1}):
            with self.assertRaises(ValueError):
                fit.generate(2,[good],(p,b),**kwargs)
        with self.assertRaises(ValueError):
            fit.values(2,[([-1],0)],[[0,0]])
        for table in ([0],[0,2],[0,False],[0,0.1]):
            with self.assertRaises(ValueError):
                fit.values(2,[good],[table])
        self.assertEqual(fit.evidence([good],2).shape,(1,34))

    def test_advantage_interface(self):
        rows = [([0],0),([1],0)]
        p,b = np.zeros((2,2)),np.zeros((2,6))
        for bad in ((np.eye(2),b), (np.eye(2,k=1),b),
                    (p[:1],b), (p,b[:1]), (p,b+1.01),
                    (np.array([[0.,0.],[np.nan,0.]]),b), (p,b+np.inf)):
            with self.assertRaises(ValueError):
                fit.generate(2,rows,bad)
            with self.assertRaises(ValueError):
                fit.rerank(2,rows,[[0,0]],bad)
        mask = ref.compatible(2,rows)
        for bad_future in (b+np.inf,b-1.,b+1.1,b+np.nan):
            with self.assertRaises(ValueError):
                fit.costs(2,rows,bad_future,p,mask)


if __name__ == "__main__":
    unittest.main()
