"""Synthetic probes of masking, perturbations, activation and held boundaries."""
import math
import unittest
import numpy as np
if __package__:
    from . import rank_check as k,returns_review as r
else:
    import rank_check as k,returns_review as r


class Selection(unittest.TestCase):
    def setUp(self):
        self.gen=np.random.default_rng(1813)
        self.weights=self.gen.integers(-32,33,(2,9,2,3),dtype='i2')
        self.x=self.gen.integers(36,size=(2,32,8),dtype='i2')
        self.x[:,:2]=r.ANCHORS
        self.y=self.gen.integers(2,size=(2,32,8),dtype='i1')

    def test_emission(self):
        result=[]
        for i in range(-3072,3073):
            q=32*math.tanh(i/512)
            result.append(int(math.copysign(math.floor(abs(q)+.5),q)))
        np.testing.assert_equal(result,r.CURVE)
        bank,idx=r.variants(self.weights)
        out=r.simulate(bank,self.x)
        for n in range(2):
            for j,b in enumerate(bank[n]):
                t=0
                for f,symbol in enumerate(self.x[n,-1]):
                    d,h,c=map(int,b[symbol//2])
                    s=2*int(symbol%2)-1
                    t=result[3072+32*s*d+t*(h+s*c)]
                    self.assertEqual(t,out[n,j,-1,f])
        init=r.STEPS.index((3,2,0,1))
        np.testing.assert_array_equal(out[:,init],26*(2*(self.x%2)-1))

    def test_alias(self):
        bank,ids=r.variants(np.zeros_like(self.weights))
        self.assertEqual(len(set(ids[0])),5)
        for row,t in zip(bank,ids,strict=True):
            flat=list(map(np.ndarray.tobytes,row))
            self.assertEqual(t.tolist(),[flat.index(x) for x in flat])
        np.testing.assert_array_equal(r.half(np.arange(-3,4)),[-2,-1,-1,0,1,1,2])

    def test_held(self):
        _,x,y=r.evaluate(self.weights,self.x,self.y)
        v=self.y.copy()
        v[:,16:24]=1-v[:,16:24]
        _,f,e=r.evaluate(self.weights,self.x,v)
        np.testing.assert_array_equal(x,f)
        np.testing.assert_array_equal(y[:,:,0],e[:,:,0])
        self.assertFalse(np.array_equal(y[:,:,1],e[:,:,1]))
        v=self.y.copy()
        v[:,24:]=1-v[:,24:]
        _,f,e=r.evaluate(self.weights,self.x,v)
        np.testing.assert_array_equal(x,f)
        self.assertFalse(np.array_equal(y,e))

    def test_masks(self):
        mask=np.asarray([[1,0,1,1]],dtype=bool)
        loss=np.array([[[.25,.25],[.25,.25],[.125,.125],[.125,.25]]])
        y=k.labels('misplaced',mask,loss)
        np.testing.assert_array_equal(y,[[6.25,0,0,12.5]])
        pred=np.array([[1,1e6,2,2]],dtype='f4')
        result,z=k.assessment(pred,mask,loss)
        self.assertEqual([2],result['choices'])
        self.assertEqual(z['invalid_unmasked'],1)
        self.assertEqual(z['regret'],0)

    def test_exact_zero(self):
        z=np.array([[26,-26,0,0,0,0,0,0]],dtype='i2')
        y=np.array([[1,1,0,0,0,1,0,1]],dtype='i1')
        self.assertEqual(r.exact_sign(z,y),0)
        self.assertAlmostEqual(r.calibrate(z[:,None,None],y[:,None])[0][0,0,1],0,places=13)


if __name__=='__main__':
    unittest.main()
