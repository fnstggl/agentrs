"""Small adverse controls for the independent receiver readback."""
import unittest
import numpy as np
if __package__:
    from . import read_reuse as r
else:
    import read_reuse as r


class ReuseTest(unittest.TestCase):
    def test_wire(self):
        slots=list(reversed(range(24)))
        self.assertEqual(r.decode(b'',slots,True),[])
        packet=bytes([0,1,2,7,14,23])
        self.assertEqual(r.decode(packet,slots,True),[23,21,20,15,8,22])
        for bad in [[0,1,2],[0,2,2,3,4,5],[0,1,2,3,4,24],[1,2,3,4,5,6],[0,2,1,3,4,5]]:
            with self.assertRaises(ValueError):
                r.decode(bytes(bad),slots,False)
        with self.assertRaises(ValueError):
            r.decode(packet,[0]*24,False)

    def test_guard_requires_both_and_ignores_uninterpretable(self):
        x=r.orders(15,list(range(24)))
        u=x[3][1]//4
        v=x[7][1]//4
        y=[8]*16
        self.assertFalse(r.guard([u],x,y)[0])
        y[3]=-4
        self.assertTrue(r.guard([u],x,y)[0])
        y[7]=1
        self.assertTrue(r.guard([u,v],x,y)[0])
        y[7]=8
        self.assertFalse(r.guard([u,v],x,y)[0])
        y[3]=5
        self.assertFalse(r.guard([u],x,y)[0])
        # Two predicates can pass despite disagreeing on unmeasured slots.
        y[3]=4
        missing=sorted(set(range(1,24))-{z[1]//4 for z in x[3:11]})
        for extra in [missing[:4],missing[-4:]]:
            self.assertTrue(r.guard([0,u]+extra,x,y)[0])

    def test_energies(self):
        base=np.arange(576).reshape(24,24)
        base=base+base.T
        np.fill_diagonal(base,0)
        self.assertTrue(np.array_equal(r.adjusted(base,[]),base))
        keys=[2,5,6,8,12,19]
        switched=r.adjusted(base,keys)
        self.assertTrue(np.array_equal(switched,switched.T))
        self.assertEqual(int((switched==4096).sum()),30)
        self.assertEqual(int((switched==-4096).sum()),216)
        self.assertEqual(base[0,1],switched[0,1])
        self.assertFalse(switched.diagonal().any())

    def test_paired_law(self):
        h=37
        x=r.orders(h,list(range(24)))
        self.assertEqual(len(x),16)
        ids=[w[1]//4 for w in x[3:11]]
        self.assertEqual(len(set(ids)),8)
        self.assertEqual([v%2 for v in ids],[0]*4+[1]*4)
        for mode in [2,3]:
            groups=[list(range(i,i+6))for i in range(0,24,6)]
            z=r.W.clean([mode,0,groups],x)
            self.assertEqual(z[3:11].tolist(),[4 if i<6 else 8 for i in ids])
            self.assertEqual(z[2],4 if mode==2 else 1)

    def test_probability(self):
        # With one comparison on each side, both must agree.
        self.assertAlmostEqual(r.guard_probability([(1,1),(0,0)]),.9**2)
        self.assertAlmostEqual(r.guard_probability([(1,0),(0,0)]),.9/80)
        self.assertEqual(r.guard_probability([(0,0)]*8),0)
        self.assertEqual(r.guard_probability([]),0)
