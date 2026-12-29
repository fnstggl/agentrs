import unittest
from mentor_trial import torch,M,S


class Teaching(unittest.TestCase):
    def setUp(self):
        rng=torch.Generator().manual_seed(900)
        self.p=S.initial(rng)+.1
        self.g=[(torch.randn(4,9,19,generator=rng),torch.rand(4,9,generator=rng)) for _ in range(3)]

    def test_gradient(self):
        def obj(p):
            w=M.fit(p,self.g[:2],torch.Generator().manual_seed(14))
            return M.loss(w,self.g[-1])
        p=self.p.clone().requires_grad_()
        grad=torch.autograd.grad(obj(p),p)[0]
        u=grad/grad.norm()
        diff=(obj(p+.001*u)-obj(p-.001*u))/.002
        self.assertTrue(float(grad.norm())>.001)
        self.assertAlmostEqual(float(diff.detach()),float(grad.norm()),delta=.001)

    def test_teaching(self):
        base=S.initial(torch.Generator().manual_seed(6))
        a=M.train(base,self.p,self.g,42,6)
        b=M.train(self.p,self.p,self.g,42,6)
        self.assertFalse(torch.equal(a,b))
        self.assertTrue(torch.equal(a,M.train(base,self.p,self.g,42,6)))

    def test_mask(self):
        w=torch.ones(19)
        x,y=self.g[0]
        y[:,-1]=-1
        v=M.loss(w,(x,y))
        x[:,-1]=100.
        self.assertTrue(torch.equal(v,M.loss(w,(x,y))))


if __name__=='__main__':
    unittest.main()
