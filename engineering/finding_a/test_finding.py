"""Invariants, using only development examples, no fitted data imported."""
import unittest
import numpy as np
from moments import fit,read,basis,known,sci
from representation import moment,D
from benchmark import scaled
from calibrate import train,features,early_features,apply

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x,cls.y = sci.world(3342,'joint')
        cls.x = cls.x[:48]
        cls.y = cls.y[:32]
        cls.h = list(fit(53,[32],True))[0][1]

    def test_nested_and_budget(self):
        _,h,m = next(fit(53,[32,64],True))
        _,p,n = next(fit(53,[32],False))
        self.assertEqual(len(p),3)
        self.assertEqual(len(h),10)
        self.assertEqual(n,m)
        self.assertEqual(n,sci.train(53,32)[1])
        np.testing.assert_array_equal(self.h,h)
        self.assertTrue(np.all(h>=0))
        self.assertTrue(np.all(h[:,-1]>0))

    def test_psd(self):
        x = self.x
        for k in basis(x,x):
            self.assertGreaterEqual(np.linalg.eigvalsh(k).min(),-1e-9)

    def test_observation_permutation_and_queries(self):
        x,y,h = self.x,self.y,self.h
        p = read(h,x,y)
        np.testing.assert_allclose(p,read(h,np.vstack([x[:32][::-1],x[32:]]),y[::-1]),atol=1e-10)
        np.testing.assert_allclose(p[:1],read(h,x[:33],y),atol=1e-10)
        np.testing.assert_allclose(-p,read(h,x,-y))
        self.assertGreater(np.linalg.norm(p-read(h,x,np.roll(y,1))),1e-4)
        self.assertTrue((read(h,x,[])==0).all())
        np.testing.assert_allclose(p,read(h,x[:,::-1],y),atol=1e-10)

    def test_sequential_conditioning(self):
        heads = self.h
        all_pred,ws = read(heads,self.x,self.y,True)
        self.assertAlmostEqual(ws.sum(),1)
        k = np.tensordot(heads[:,:-1],basis(self.x,self.x),axes=1)
        for j,c in enumerate(k):
            cov = c+heads[j,-1]*np.eye(len(c))
            mean = np.zeros(len(c))
            for i,obs in enumerate(self.y):
                row = cov[:,i].copy()
                mean += row*(obs-mean[i])/cov[i,i]
                cov -= np.outer(row,row)/cov[i,i]
            np.testing.assert_allclose(mean[32:],all_pred[j],atol=1e-9)

    def test_noise_and_scale(self):
        for family in ('switch','wave'):
            x,y=sci.world(33840,family)
            z,w=scaled(33840,family)
            np.testing.assert_array_equal(z[:64],x[:64])
            np.testing.assert_allclose(z[64:],1.5*x[64:])
            np.testing.assert_array_equal(y[:64],w[:64])
            self.assertFalse(np.allclose(w[64:],y[64:]))
            baseline=known(family,x,[])
            np.testing.assert_allclose(baseline,0. if family=='switch' else np.exp(-np.mean(x*x,axis=1)))

    def test_calibration(self):
        mats = {k:next(train(968,'related',(3,),gate=k))[1] for k in ('early','blind','full')}
        first = next(train(968,'related',(3,4),replay_to=3))[1]
        np.testing.assert_allclose(first,mats['full'])
        x,y=self.x,self.y
        noisy=y.copy()
        noisy[8:]=np.roll(noisy[8:],1)
        np.testing.assert_array_equal(early_features(x,y),early_features(x,noisy))
        self.assertGreater(np.linalg.norm(features(x,y)[2]-features(x,noisy)[2]),1e-4)
        self.assertEqual(mats['full'].shape,(30,13,2))
        self.assertEqual(mats['early'].shape,mats['full'].shape)
        self.assertEqual(mats['blind'].shape,(2,13,2))
        p = apply({'a':first},x,y)
        for key,v in apply({'a':first},x,-y).items():
            np.testing.assert_allclose(v,-p[key])

    def test_moment(self):
        rng=np.random.default_rng(37)
        X,y=rng.normal(size=(32,D)),rng.normal(size=32)
        U=np.linalg.qr(rng.normal(size=(D,D)))[0]
        m=moment(X,y)
        np.testing.assert_allclose(m,m.T)
        np.testing.assert_allclose(moment(X@U,y+3),U.T@m@U,atol=1e-12)

if __name__=='__main__':
    unittest.main()
