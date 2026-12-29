import unittest
from mentor_trial import S,torch
from swm2.v3gpu import consequence as C


class Counterfactual(unittest.TestCase):
    def setUp(self):
        r=C.rng(42)
        self.archive=[(torch.randn(5,8,19,generator=r),torch.rand(5,8,generator=r)) for _ in range(6)]
        self.parent=S.initial(r)+.03

    def test_credit(self):
        q=self.parent.clone().requires_grad_()
        a,b=C.objectives(q,self.archive,120)
        first,second=[torch.autograd.grad(v,q)[0] for v in (a,b)]
        self.assertGreater(float(second.norm()),1e-6)
        self.assertFalse(torch.equal(first,second))
        # Numerical derivative through the entire teaching chain.
        d=second/second.norm()
        fin=(C.objectives(q+.002*d,self.archive,120)[1]-C.objectives(q-.002*d,self.archive,120)[1])/.004
        self.assertAlmostEqual(float(fin.detach()),float(second.norm()),delta=.00015)

    def test_intervention(self):
        def get(teacher,goal):
            return C.generation(self.parent,teacher,self.archive,201,goal,steps=3)[0]
        a=get(self.parent,'via')
        self.assertTrue(torch.equal(a,get(self.parent,'via')))
        self.assertFalse(torch.equal(a,get(self.parent,'direct')))
        self.assertFalse(torch.equal(a,get(S.initial(C.rng(55)),'via')))
        self.assertFalse(torch.equal(C.student(self.parent,self.archive[:3],221),
                                     C.student(a,self.archive[:3],221)))


if __name__=='__main__':
    unittest.main()
