"""Counterfactual construction and nomination tests on synthetic data."""
import unittest
import numpy as np
if __package__:
    from .read_world import OPEN,world,signal,ols
    from .read_pairs import construction,decode,forecasts,rollout,pick,synthetic
    from .read_alt import boxed,counters
else:
    from read_world import OPEN,world,signal,ols
    from read_pairs import construction,decode,forecasts,rollout,pick,synthetic
    from read_alt import boxed,counters


class Edits(unittest.TestCase):
    def test_trial(self):
        for kind,n in (('Fade',320),('Trail',800)):
            s=world(776,kind)[0]
            a,block=construction(s)
            self.assertEqual(len(a),n)
            self.assertEqual(len(block),1+3*n)
            np.testing.assert_array_equal((block!=block[0]).sum(1),
                                          np.repeat([0,2,1,3],[1,n,n,n]))
            for j,(p,u,v,k) in enumerate(a,start=1):
                h=decode(block[j+2*n])
                self.assertEqual(h[1][p][u],s[1][p][v])
                self.assertEqual(h[1][p][v],s[1][p][u])
                if k<2:
                    self.assertNotEqual(h[1][p][5+u],s[1][p][5+u])
                else:
                    self.assertNotIn(h[2][u],(s[2][u],u))

    def test_feature(self):
        x=OPEN+synthetic(16)
        s=world(312,'Trail')[0]
        y=signal(s,x)[0]*.92+1.1
        m,p=construction(s)
        d,_=forecasts(p,m,x,y,synthetic(32))
        self.assertEqual(d['pair'].shape,(800,119))
        trial=rollout(p,x)
        for i in (0,203,284,1544,2400):
            u=signal(decode(p[i]),x)[0]
            np.testing.assert_array_equal(trial[i],u.ravel())
            np.testing.assert_allclose(ols(u,y),d['head'][i],atol=1.e-13)
        self.assertLess(d['loss'][0],1.e-24)

    def test_select(self):
        self.assertEqual(pick([0.,0.,-1.]),0)
        self.assertEqual(pick([.1,.1000000000001]),1)
        self.assertEqual(pick([-1.,.2,.3]),3)
        self.assertEqual(pick([.4e-12,-1.]),0)

    def test_alt(self):
        x=np.array([1,8,16,32])
        self.assertAlmostEqual(boxed(x,-1.04*x-1,-1),0.)
        self.assertGreater(boxed(x,-1.04*x-1,1),0.)
        fake=dict(accepted=0,exchanges=0,projected=0,evaluations=120,
                  static=0.,search_evaluations=120,context_ticks=0,attempts=0,
                  orders=1920,snapshots=0,resampled=0)
        counters(fake,16,1,[])
        with self.assertRaises(ValueError):
            counters(fake|dict(orders=1919),16,1,[])


if __name__=='__main__':
    unittest.main()
