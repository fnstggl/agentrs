"""Small independent regression tests for the global verifier."""
import unittest
import numpy as np
if __package__:
    from . import buyer_check as b,global_check as c
else:
    import buyer_check as b,global_check as c


class Check(unittest.TestCase):
    def test_truth(self):
        words=[[],[0,1],[2,3],[3,4],c.ident.universal(1)]
        for i in range(5):
            words.extend([c.ident.parity(i),c.ident.split(i),c.ident.split(i,1,True)])
        expected=np.array([[c.ident.clean(m,w) for m in c.ident.worlds()] for w in words])
        self.assertTrue(np.array_equal(expected,c.render(c.pack(words))))

    def test_mask_search(self):
        x=[[],[0,1],[3,4],[2,15,12,31],[67,59,53,1,6],[2,4,12]]
        y=[1,0,0,1,1,0]
        words=x+[[3,6,5,28,28,9],[0,1],[3,4,25,62,70,75,11]]
        z=c.pack(words)
        c.expansion(z)
        table=np.empty(2*c.D)
        goals=np.linspace(.1,.9,len(z))
        heads=c.heads(y)
        second=float(np.mean(goals**2))
        pair=c.pack(x)
        best=c.library().score_global(len(x),pair.ctypes.data,sum(a<<j for j,a in enumerate(y)),
             len(goals),goals.ctypes.data,heads.ctypes.data,second,table.ctypes.data)
        candidate=np.r_[best,np.arange(0,2*c.D,127),c.IDS].astype('i4')
        votes=c.render(z,candidate)
        h=c.calibrated(votes[:len(x)],y)
        prediction=h[np.arange(len(h)),votes]
        loss=np.mean((goals[:,None]-prediction)**2,axis=0)
        np.testing.assert_allclose(loss,table[candidate],rtol=0,atol=2.e-14)
        self.assertLessEqual(loss[0]-loss.min(),1.1e-12)

    def test_gain(self):
        # Explicitly condition on both answers and average squared changes.
        z=c.render(c.pack([[],[0,1],[9,14],[3,4,48]]))
        q=c.priors(z,[1,0,1,0])
        a=c.render(c.pack([[5,9],[0,1,8+9],[],[3,4],[1,2,9]]))
        mean=a.mean(axis=0)
        K=(mean,a.T@a.astype(float)/len(a))
        probs,gains=b.independent(a,q,K)
        candidates=c.RATES[:,a].transpose(1,2,0)
        for i,w in enumerate(candidates):
            p=(q*w).sum()
            self.assertAlmostEqual(p,probs[i])
            posterior_y=q*w/p
            posterior_n=q*(1-w)/(1-p)
            effects=[((posterior_y-posterior_n)*future).sum() for future in candidates]
            self.assertAlmostEqual(p*(1-p)*np.mean(np.square(effects)),gains[i])

    def test_invalid(self):
        for w in ([8],[13],[94],[0]*11):
            with self.assertRaises(ValueError):
                c.pack([w])


if __name__=='__main__':
    unittest.main()
