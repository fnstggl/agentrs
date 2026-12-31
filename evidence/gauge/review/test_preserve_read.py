"""Small counterexamples for the dependency-preservation reader."""
import unittest
import numpy as np
if __package__:
    from . import preserve_read as r
else:
    import preserve_read as r

p = r.p


class Check(unittest.TestCase):
    def test_signed_canonicalization(self):
        terms = np.array([[-8,-5,6],[3,7,-8]]*9)
        edited,ids = p.bank(terms)
        self.assertEqual(edited[0,:2].tolist(),[[8,-5,6],[-3,7,-8]])
        self.assertEqual(terms[0,0],-8)
        # Pooled first/second drives average 2.5. Both halving operations
        # and the interaction binding use the then-current signed values.
        idx = next(i for i in ids if p.decode(i)==[2,1,1,2])
        self.assertEqual(edited[idx,:2].tolist(),[[3,-3,0],[0,4,2]])
        self.assertEqual(p.halve(np.arange(-3,4)).tolist(),[-2,-1,-1,0,1,1,2])

    def test_duplicate_weights_and_silent_slots(self):
        w,ids = p.bank(np.zeros((18,3),int))
        self.assertEqual(len(ids),5)
        self.assertEqual(ids.tolist(),[0,54,56,57,59])
        z = p.all_states(w,[[32]*8])
        self.assertLess(len({z[i].tobytes() for i in ids}),len(ids))
        rec,table = r.expected(w[0],1)
        self.assertTrue((table==0).all())
        self.assertEqual(rec['raw'].count('["gather",0,'),3)
        self.assertEqual(rec['units'],14652)
        with self.assertRaises(ValueError):
            r.transition(dict(rec,units=14615),w[0],1)
        # Even a content hash updated after the change cannot excuse rewiring.
        broken = rec['raw'].replace('["combine",2,3]','["combine",2,2]')
        _,_,a,b = r.first.functions()
        h = r.src.sha(broken.replace('@product@',a).replace('@curve@',b).encode())
        with self.assertRaises(ValueError):
            r.transition(dict(rec,raw=broken,sha=h),w[0],1)

    def test_signed_restoration(self):
        a = np.array([[32,-32,-32],[-32,32,32]]*9)
        b,s = r.state.controls(a,'sham')
        normal,reference = r.expected(a,1)
        reversed_graph,reversed_table = r.expected(b,s)
        self.assertNotEqual(normal['sha'],reversed_graph['sha'])
        self.assertTrue(np.array_equal(reference,reversed_table))
        self.assertTrue(np.array_equal(r.transition(normal,a,1),reference))
        w,ids = p.bank(a)
        words = np.arange(36).reshape(3,12)
        z = p.all_states(w,words)
        for i in ids:
            self.assertTrue(np.array_equal(r.vm.execute(r.expected(w[i],1)[1],words),z[i]))

    def test_fitted_head(self):
        y = np.arange(24).reshape(3,8)%2
        z = np.random.default_rng(619).integers(-32,33,(72,3,8))
        h,ll = p.calibrate(z,y)
        for i in (0,44,71):
            expected,_,logs,_ = r.vm.head(z[i],y)
            self.assertTrue(np.allclose(h[i],expected,rtol=0,atol=1.e-13))
            self.assertAlmostEqual(ll[i],np.log(np.exp(logs).mean())/y.size,places=13)

    def test_charge(self):
        f = dict(cpu=1.,wall=2.,kib=524288)
        source = dict(cost=f)
        fees = dict(cost=dict(cpu=5.,wall=10.,kib=524288),release=f,change=f)
        self.assertTrue(r.charged(fees,source,f,f,True))
        over = dict(f,cpu=2.)
        self.assertFalse(r.charged(dict(fees,cost=dict(fees['cost'],cpu=6.)),source,f,over,True))
        with self.assertRaises(ValueError):
            r.charged(fees,source,f,over,True)


if __name__=='__main__':
    unittest.main()
