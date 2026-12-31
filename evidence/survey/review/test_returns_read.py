"""Adversarial local tests on invented arrays."""
import unittest
import numpy as np
import torch
if __package__:
    from . import returns_read as r, policy_read as p
else:
    import returns_read as r, policy_read as p


class Offers(unittest.TestCase):
    def test_blind_and_phase(self):
        y = np.arange(52).reshape(1,4,13)
        known = np.zeros((1,24,24),bool)
        known[:,0,0] = 1
        q = (np.arange(576).reshape(1,24,24)%61-30).astype(np.int16)
        x = r.descriptors(known,q,y)
        other = r.descriptors(known,np.where(q!=0,1,0),y)
        np.testing.assert_array_equal(r.descriptors(known,-q,y),x)
        np.testing.assert_array_equal(x[:,:,:12],other[:,:,:12])
        self.assertTrue(np.any(x[:,:,12:]!=other[:,:,12:]))

    def test_zero_sign(self):
        field = np.zeros((1,576),np.int8)
        field[0,[0,1]] = 1
        z = np.zeros((1,3,24,24),np.int16)
        z[0,:,0,0] = [31,30,-31]
        h,n,opposite,ties = r.score(field,z,np.full(7,10))
        self.assertEqual(n.tolist(),[1])
        self.assertEqual(h.tolist(),[[0,1,1]])
        self.assertEqual(opposite.tolist(),[[1,1,0]])
        self.assertEqual(ties.tolist(),[[1,0,1]])

    def test_credit_and_prices(self):
        h = np.array([[12,16,15,15,19,22,19,17,21,16]])
        a,b,c = p.returns(h,np.array([25]))
        self.assertEqual([a.argmax(),b.argmax(),c.argmax()],[3,0,0])
        self.assertAlmostEqual(float((b-c)[0,0]),4./25-.001)
        x = np.zeros((1,4,36))
        self.assertTrue(np.array_equal(p.targets('miscredit',(x,a,b,c))[1][0],b[0,[3,0,1,2]]))
        with self.assertRaises(ValueError):
            p.returns(h,np.array([20]))

    def test_policy_adjoint(self):
        theta = [q.detach().double().requires_grad_() for q in p.initialize(12,12)]
        x = torch.arange(144,dtype=torch.float64).reshape(3,4,12)/120
        y = x[:,:,0]**2
        d = torch.autograd.grad(p.loss(theta,x,y),theta)[0]
        v = torch.cos(torch.arange(384).reshape_as(d).double())/16
        with torch.no_grad():
            h = 1.e-5
            plus = p.loss([theta[0]+h*v,*theta[1:]],x,y)
            minus = p.loss([theta[0]-h*v,*theta[1:]],x,y)
        self.assertAlmostEqual(float((d*v).sum()),float((plus-minus)/(2*h)),places=8)


if __name__=='__main__':
    unittest.main()
