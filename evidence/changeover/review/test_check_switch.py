"""Synthetic local checks of confirmation, digit bounds and the fitted head."""
import unittest
import numpy as np

if __package__:
    from . import check_switch as c
else:
    import check_switch as c


class TestSwitch(unittest.TestCase):
    def test_pending(self):
        z=next(c.paired_recipes())
        lines=[[0],[3],[0,3],[3,3],[3,5,3],[3,0,3],[3,3,3]]
        q=c.execute(c.vm.build('Confirm',z).dump().encode(),lines)
        self.assertEqual(q,[c.channels('Confirm',z,w) for w in lines])
        self.assertEqual(q[0],q[1])
        self.assertNotEqual(q[2],q[3])
        self.assertEqual([x[0] for x in q],[0,0,0,1,0,0,1])
        self.assertEqual(c.channels('Original',c.BASE,[0,3]),c.channels('Original',c.BASE,[3,3]))

    def test_bad_digits(self):
        for z in (-1,41,41*64,41*64**2,64**3):
            with self.assertRaises(ValueError):
                c.unpack(z)
            with self.assertRaises(ValueError):
                c.vm.decode([z])

    def test_rank_zero(self):
        x=[[0,0,0]]*16
        for s in (-1,1):
            y=[s*t for t in range(1,17)]
            expected=[s*8.5]+[s*3.5]*3
            self.assertEqual(c.head(x,y),expected)
            np.testing.assert_allclose(c.vm.refit(x,y),expected,atol=1e-12,rtol=0)

    def test_noise_and_rejection(self):
        g=c.FIXTURE
        unit=c.host.sensor(g,c.world(g,'Confirm'))
        for word in ([0],None):
            with self.assertRaises(ValueError):
                unit(word)
        u=unit([])
        v=unit([0,0])
        for word in ([0]*9,[True],[1.2],[10],[-1]):
            with self.assertRaises(ValueError):
                unit(word)
        self.assertEqual([u,v,unit([3])],c.replay(g,'Confirm',c.OPEN+[[3]]))

    def test_disjoint_symbols(self):
        coverage=set.union(*(set(zip(*c.family(t))) for t in range(3)))
        self.assertEqual(coverage,set(c.product((-1,0,1),repeat=3)))
        for v in c.paired_recipes():
            self.assertGreaterEqual(c.witness(v)[16]['minimum_gap'],9)
        self.assertLess(c.joint()['error_at_most'],.034)


if __name__=='__main__':
    unittest.main()
