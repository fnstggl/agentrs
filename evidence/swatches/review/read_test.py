"""Independent receiver, witness and accounting fixtures with corruption checks."""
import unittest
from collections import Counter
import numpy as np
if __package__:
    from . import read_math as m,read_active as a,read_bound as b,read_deploy as d,read_service as s
else:
    import read_math as m, read_active as a, read_bound as b, read_deploy as d, read_service as s


class Verify(unittest.TestCase):
    def test_lags_and_overlap(self):
        orders=[[0,3,15],[12,3,15]]
        for mode in (0,1):
            u,v=m.simulate([mode,[]],orders)
            self.assertTrue(np.array_equal(u,v))
        for mode in (2,3):
            self.assertEqual(m.simulate([mode,m.KEYS],orders).tolist(),[[0,1,0],[0,0,1]])
            self.assertEqual(m.simulate([mode,m.KEYS],[[0,3,3,15]]).tolist(),[[0,1,1,mode-2]])

    def test_aliases(self):
        q=[v^37 for v in m.KEYS]
        for mode in (2,3):
            self.assertIsNone(m.witness([mode,q],[mode,m.KEYS]))
        x=m.FRAMES[0].tolist()
        self.assertIsNone(m.witness([2,m.KEYS],[2,x]))
        self.assertEqual(len(m.witness([3,m.KEYS],[3,x])),4)
        self.assertEqual(len(m.witness([2,x],[3,x])),4)
        x[0],x[1]=x[1],x[0]
        self.assertEqual(len(m.witness([3,m.KEYS],[3,x])),2)
        self.assertEqual(b.structural()['witnesses'],28)

    def test_stars(self):
        for mode in (2,3):
            x=np.array([a.spokes(i,range(j,j+16)) for i in m.KEYS for j in range(0,64,16)])
            p=m.simulate([mode,m.KEYS],x)
            self.assertTrue((p[:,1::2]==m.NEAR[x[:,::2],x[:,1::2]]).all())
            self.assertTrue((p[:,2::2]==p[:,1:-1:2]).all())
        self.assertEqual(len(set(a.CODE)),7)
        self.assertEqual([len(z) for z in a.GATES],[10]*21)

    def test_active_solver(self):
        with self.assertRaises(ValueError):
            a.match({10:{a.FAR[0]},12:{a.FAR[0]}})
        hidden=6
        self.assertEqual(sorted(a.compressed(v,hidden)
                         for v in a.PAIR+a.FAR+[a.EMPTY]),m.KEYS)
        with self.assertRaises(ValueError):
            a.possible([[0,1]],[[0,0]],0,2,{a.EMPTY:0,a.PAIR[0]:1},{},6)

    def test_prices_and_forcing(self):
        # Third report differs on the comparison chosen by the paid boundary.
        x=np.asarray([[[0,3,15,3]+[3]*28]])
        y=np.asarray([[0,0,1,1]+[1]*28])
        for mode in (2,3):
            self.assertEqual(d.cost_at_boundaries(mode,x,y,False)[0],1)
        self.assertTrue(m.eligible(dict(cpu=5.,kib=524288,wall=8.)))
        self.assertFalse(m.eligible(dict(cpu=5.,kib=524289,wall=8.)))
        with self.assertRaises(ValueError):
            m.total(dict(cpu=-1.,kib=32,wall=2.))

    def test_tamper(self):
        with self.assertRaises(ValueError):
            m.simulate([3,[0]*64],[[0,1]])
        with self.assertRaises(ValueError):
            m.simulate([2,m.KEYS],[[64]])
        with self.assertRaises(ValueError):
            d.o.verify(dict(x=[[0]*32]*32,y=[[0]*32]*32),Counter())
        with self.assertRaises(ValueError):
            b.directly_known([[0,1]+[1]*30,[0,1]+[1]*30],[[0,0]+[1]*30,[0,1]+[1]*30])


if __name__=='__main__':
    unittest.main()
