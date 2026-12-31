import unittest
import numpy as np
if __package__:
    from . import precedence_math as m, precedence_practice as p, precedence_guidance as gu
else:
    import precedence_math as m, precedence_practice as p, precedence_guidance as gu


class Practice(unittest.TestCase):
    def test_derivation(self):
        _,_,offer=p.schedule(871,150)
        layouts,allowed,_=p.devices(871,150)
        targets,k=p.short(offer,layouts,allowed)
        replay=p.prefix(offer.reshape(50,-1,3),layouts,allowed)
        np.testing.assert_array_equal(targets,replay.reshape(targets.shape))
        self.assertEqual(set(k.ravel()),set(range(4)))

    def test_public_bits(self):
        x,y,keys,offer,reports,sign,labels=p.batch(871,0)
        a,s=p.likelihood(y,reports)
        b,t=p.likelihood(1-y,1-reports)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(s,1-t)
        # First ticks on probes do not enter the count likelihood.
        reports[:,:,:,0]^=1
        np.testing.assert_array_equal(a,p.likelihood(y,reports)[0])
        f,flat=p.features(x[:2],y[:2],keys[:2])
        mapping=m.rng(619).permutation(20)
        np.testing.assert_array_equal(f,p.features(mapping[x[:2]],y[:2],mapping[keys[:2]])[0])
        np.testing.assert_array_equal(flat,p.features(x[:2],np.zeros_like(y[:2]),keys[:2])[0])

    def test_cut(self):
        a=[m.INDEX[t] for t in [(0,1),(1,2),(2,0)]]
        b=[m.INDEX[t] for t in [(0,1),(2,0),(0,2),(1,0)]]
        for mode in (4,5):
            spec=[mode,list(range(30))]
            self.assertEqual(m.simulate(spec,[a]).tolist(),[[0,0,0]])
            self.assertEqual(m.simulate([mode-2,spec[1]],[a]).tolist(),[[0,0,1]])
            self.assertEqual(m.simulate(spec,[b])[0,-1],1)

    def test_direction(self):
        rng=m.rng(845)
        q=rng.random((900,4))
        q/=q.sum(1,keepdims=True)
        layouts=np.array([rng.permutation(30) for _ in range(8)])
        for mode in (2,3):
            np.testing.assert_array_equal(gu.objective(q,layouts,mode),
                                          gu.objective(q,m.TRANSPOSE[layouts],mode))


if __name__=='__main__':
    unittest.main()
