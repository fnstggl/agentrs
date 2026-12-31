"""Finite fixtures for the population-limit audit."""
from fractions import Fraction as F
from itertools import product
import unittest
import numpy as np
if __package__:
    from . import conditional_check as v
else:
    import conditional_check as v


class ConditionalTests(unittest.TestCase):
    def test_spectral_product(self):
        # Four masks on one bit pair in a toy gate law with p=1/3.
        p=F(1,3)
        for both in (F(0),p*p,p):
            pair={(1,1):both,(0,1):p-both,(1,0):p-both,(0,0):1-2*p+both}
            rho=(both-p*p)/(p*(1-p))
            for truth in range(16):
                def bit(i,j):
                    return (truth>>(2*i+j))&1
                risk=ind=0
                for i,j,k,h in product((0,1),repeat=4):
                    if bit(i,j)!=bit(k,h):
                        risk+=pair[i,k]*pair[j,h]
                        ind+=p**(i+j+k+h)*(1-p)**(4-i-j-k-h)
                self.assertLessEqual(risk,max(1,1-rho)*ind)

    def test_categorical(self):
        inputs=np.array([201,0,17,23,0,501,0,9,14,8,6,1,0,0,9,4711,831])
        for sign in (0,1):
            out,tv=v.complete_bins(inputs,sign)
            self.assertLess(tv,1.e-13)
            exact=inputs.astype(float)*15.**(np.arange(17) if sign else np.arange(16,-1,-1))
            x=np.random.default_rng(3).choice(17,size=1000,p=exact/exact.sum())
            z=np.random.default_rng(3).random(1000)
            np.testing.assert_equal(x,np.searchsorted(out,z,side='right'))

    def test_readers(self):
        words=np.zeros((3,13),dtype='u4')
        words[0,:3]=[16+16*3+4,1,9]
        words[1,:3]=[16+16*3+4,3,8]
        words[2,:4]=[16+16*3+4,16+16*3+9,1,10]
        ids=np.tile(np.arange(v.M,dtype='u4'),(len(words),1))
        targets=ids[0]
        for kind in (2,3):
            actual=v.count_ones(kind,ids,words)
            expected=np.zeros(3)
            for profile in v.a.rules()[targets]:
                mode,rule=v.a.unpack([kind,0,*profile])
                expected+=[v.r.inspect((mode,rule,0),v.unpack(line))[1] for line in words]
            np.testing.assert_equal(actual,expected)
            threshold=np.ones(4096,dtype='u1')
            self.assertEqual(v.action(kind,words,threshold).tolist(),[1,int(kind==3),int(kind==3)])


if __name__=='__main__':
    unittest.main()
