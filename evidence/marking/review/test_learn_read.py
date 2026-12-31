"""Synthetic checks on the reader, including a directional derivative."""
import unittest
import numpy as np
import torch
if __package__:
    from . import learn_read as r
else:
    import learn_read as r


class Readback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self):
        return dict(features=np.zeros((3,80),dtype=np.float32),
                    loss=np.arange(9,dtype=np.int32).reshape(3,3),
                    coverage=np.array([[2,2],[1,1]],dtype=np.int32),
                    edits=np.zeros((3,3,3),dtype=np.int64))

    def test_rotation(self):
        d=self.fixture()
        _,values=r.tensors(d,True)
        self.assertEqual((16*values).tolist(),[[5,0,1],[2,3,4],[8,6,7]])
        _,original=r.tensors(d,False)
        self.assertEqual((16*original).tolist(),d['loss'].tolist())

    def test_first_tie(self):
        p=[torch.zeros_like(w) for w in r.initialize(23)]
        rows=r.validate(p,self.fixture())['rows']
        self.assertEqual(rows,[[0,0,0,0,2.5,0,0.],[0,0,6,6,7.,6,0.]])

    def test_derivative(self):
        rng=torch.Generator().manual_seed(3333)
        p=[z.double() for z in r.initialize(27)]
        x,y=[torch.randn((5,d),dtype=torch.float64,generator=rng) for d in (80,3)]
        _,_,grad=r.backward(p,x,y)
        u=[torch.randn(w.shape,dtype=w.dtype,generator=rng) for w in p]
        analytic=sum((g*v).sum() for g,v in zip(grad,u))
        def loss(jump):
            q=[w+jump*v for w,v in zip(p,u)]
            z=r.forward(q,x)[0][-1]
            return ((z-y)**2).mean()
        self.assertAlmostEqual(analytic.item(),((loss(1e-6)-loss(-1e-6))/2e-6).item(),places=7)

    def test_adam_moments(self):
        w=torch.zeros(2)
        first=torch.zeros(2)
        second=torch.zeros(2)
        start=torch.tensor([3.,-4.])
        r.step([w],[(first,second)],1,[start],5.)
        torch.testing.assert_close(first,torch.tensor([.12,-.16]))
        torch.testing.assert_close(second,torch.tensor([.00144,.00256]))
        torch.testing.assert_close(w,torch.tensor([-.0025,.0025]))
