"""Causal, temporal, masking and arithmetic falsifiers on invented tensors."""
import unittest

import numpy as np
import torch
if __package__:
    from . import practice_read as data, train_read as tr, footprint
else:
    import practice_read as data, train_read as tr, footprint


class PracticeReplay(unittest.TestCase):
    def setUp(self):
        # Invented replies on an invented input, never submitted to a meter.
        self.x = data.schedule(122,7)
        self.y = np.ones((100,32,12),np.int8)
        self.phase,self.cut = data.split(122,7)

    def test_disjoint(self):
        a,b = data.labels(self.x,self.y,self.phase,self.cut)
        self.assertFalse((a*b).any())
        self.assertTrue(np.all(np.count_nonzero(b,axis=(1,2))>0))
        c,d = data.labels(self.x,-self.y,-self.phase,self.cut)
        np.testing.assert_array_equal((c,d),(-a,-b))

    def test_temporal(self):
        before,after = data.labels(self.x,self.y,self.phase,self.cut)
        site = data.positions(self.x)[0,-1,5]
        self.assertEqual(before[0].ravel()[site],0)
        # An interior site on the final half-row has exactly two incident changes.
        self.y[0,-1,4:6] = 2
        a,b = data.labels(self.x,self.y,self.phase,self.cut)
        np.testing.assert_array_equal(before,a)
        self.assertEqual(np.count_nonzero(b!=after),1)
        self.assertEqual(b[0].ravel()[site],-after[0].ravel()[site])

    def test_consistency(self):
        self.y[1,2,3] = 2
        with self.assertRaisesRegex(ValueError,'circuit'):
            data.labels(self.x,self.y,self.phase,self.cut)
        self.y[1,2,3] = -1
        with self.assertRaisesRegex(ValueError,'sign'):
            data.labels(self.x,self.y,self.phase,self.cut)

    def test_radius(self):
        a = np.zeros((1,24,24),dtype=np.float32)
        a[0,0,0] = 1.
        for steps in (1,3):
            empty = footprint.blind(a,steps)
            self.assertEqual(int(empty.sum()),576-(2*steps+1)**2)
            self.assertFalse(empty[0,24-steps,steps])
            self.assertTrue(empty[0,steps,steps+1])
            tr.grade(tr.tensors(42),torch.tensor(a),torch.ones_like(torch.tensor(a)),
                     steps,blind=torch.tensor(empty))

    def test_grad(self):
        weights = [z.detach().double().requires_grad_() for z in tr.tensors(33)]
        x = torch.tensor([[[-1,0,0],[0,0,1],[1,0,-1]]],dtype=torch.float64)
        y = torch.tensor([[[0,1,-1],[-1,1,0],[0,1,0]]],dtype=torch.float64)
        evaluate = lambda: tr.objective(tr.forward(weights,x),y)
        d = torch.autograd.grad(evaluate(),weights)[2]
        u = torch.linspace(-1.,1.,d.numel(),dtype=torch.float64).reshape_as(d)/d.numel()**.5
        epsilon = 1.e-5
        with torch.no_grad():
            weights[2].add_(epsilon*u)
            plus = evaluate()
            weights[2].sub_(2*epsilon*u)
            minus = evaluate()
        self.assertAlmostEqual(float((plus-minus)/(2*epsilon)),float((u*d).sum()),places=8)
        pos, neg = tr.grade(weights,x,y), tr.grade(weights,-x,-y)
        for field in ('ce','size','hits'):
            self.assertEqual(pos[field], neg[field])


if __name__=='__main__':
    unittest.main()
