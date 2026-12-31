"""Independent route-pair identity, including duplicate eligibility bindings."""
from itertools import product
from random import Random
import unittest
import numpy as np
if __package__:
    from . import acquire_check as a
else:
    import acquire_check as a


class Cross(unittest.TestCase):
    def test_pairs(self):
        for n in (1,3,32):
            errors=np.array([0,1,1,2**n-1],dtype=np.uint32)
            expected=np.zeros((4,4))
            for row in product(range(4),repeat=3):
                mass=1./(4**3)
                for bit in range(n):
                    mass*=sum(1-((int(errors[k])>>bit)&1) for k in row)/3
                votes=np.bincount(row,minlength=4)/3
                expected+=mass*np.outer(votes,votes)
            np.testing.assert_allclose(a.pair(n,errors,1)[0],expected,rtol=1.e-14,atol=0)

    def test_conditional_utility(self):
        # One hypothesis clause with two equally likely deterministic options.
        # Use three independently drawn members from those two bindings.
        success=np.zeros(1440,dtype=np.uint32)
        success[:2]=1
        prior=np.zeros((3,25))
        prior[:,2]=1.
        sample=np.zeros((3,1441))
        sample[0,1]=sample[1,2]=1.
        future=np.eye(1441)[:3]
        z,p,u=a.gain(1,success,0,prior,sample,future)
        # Conditional on one successful draw, it was among bindings 0 and 1.
        # The other two draws retain the full independent 120-item prior.
        self.assertTrue(np.allclose(z,1./60))
        val=0
        law=[]
        for i,j,k in product(range(2),range(120),range(120)):
            law.append([(int(i==t)+int(j==t)+int(k==t))/3 for t in (0,1)])
        law=np.array(law)
        np.testing.assert_allclose(p[0,:2],law.mean(axis=0))
        for j in (0,1):
            w=law[:,j]
            joint_mean=(law*w[:,None]).sum(axis=0)/w.sum()
            other_mean=(law*(1.-w[:,None])).sum(axis=0)/(1.-w).sum()
            val=w.mean()*(1.-w.mean())*np.sum((joint_mean-other_mean)**2)/3
            self.assertAlmostEqual(val,u[0,j])
        self.assertEqual(u[0,2],0.)

    def test_ties(self):
        a0=np.zeros((3,256))
        a0[0,7]=4.e-13
        a0[1,8]=6.e-13
        self.assertEqual(a.choices(a0),[[0,1],[8,0],[0,1]])


if __name__=='__main__':
    unittest.main()
