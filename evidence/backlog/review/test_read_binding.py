"""Synthetic checks for retuned load evidence, gradient and temporal boundary."""
import os
import unittest
import numpy as np
if __package__:
    from . import read_binding as audit
else:
    import read_binding as audit


def example():
    r=np.random.default_rng(111346315)
    x=r.integers(28,size=(5,8,12))
    y=r.choice([-1,1],size=x.shape)
    return r,x,y


class Updated(unittest.TestCase):
    def test_reflection(self):
        r,_,_=example()
        a=r.random((15,6,13,8))
        a[...,:4]/=a[...,:4].sum(-1,keepdims=True)
        w=audit.initialize(2)[0,0]
        np.testing.assert_array_equal(audit.infer(w,a)[0],audit.mean_gain(a))
        w[9]=r.normal(size=w[9].shape)
        b=audit.opposite(a)
        np.testing.assert_array_equal(audit.opposite(b),a)
        f=audit.infer(w,a)[0]
        self.assertTrue((abs(f)<=2.0000001).all())
        np.testing.assert_allclose(f,-audit.infer(w,b)[0],atol=1e-13)

    @unittest.skipUnless(os.environ.get('BIND_READ'),'compiled reader required')
    def test_derivatives_and_replay(self):
        lib=audit.native(os.environ['BIND_READ'])
        tape=audit.inputs(204,77)
        prefix=next(tape)
        bank,_=audit.rp.bank(lib,*prefix,2)
        evidence=audit.features(lib,*prefix,2,bank)
        u,v=next(tape)
        d=audit.matrix(lib,u,v)
        target=v.reshape(100,1,96)
        sample=evidence,d,target
        state=audit.initialize(204)
        self.assertLess(audit.probe(state[0,0],*sample),1e-8)
        audit.advance(204,0,sample,sample,state)
        before=state.tobytes()
        expected=audit.advance(204,1,sample,sample,state)
        resumed=np.frombuffer(before,np.float64).copy().reshape(state.shape)
        self.assertEqual(expected,audit.advance(204,1,sample,sample,resumed))
        self.assertEqual(state.tobytes(),resumed.tobytes())
        self.assertLess(audit.probe(state[0,0],*sample),1e-8)
        new=v.copy()
        new[:,:,6:]*=-1
        after=audit.matrix(lib,u,new)
        rows=d.reshape(100,6,8,12,13)
        mutated=after.reshape(rows.shape)
        np.testing.assert_array_equal(rows[:,:,:,:7],mutated[:,:,:,:7])
        self.assertFalse(np.array_equal(rows,mutated))

    @unittest.skipUnless(os.environ.get('BIND_READ'),'compiled reader required')
    def test_rational_disagreement(self):
        lib=audit.native(os.environ['BIND_READ'])
        r,x,y=example()
        bank,_=audit.rp.bank(lib,x,y,3)
        mat=audit.rp.directions(x[0],y[0])
        a=audit.features(lib,x,y,3,bank)[0]
        stats=audit.Counter()
        audit.rational_checks(mat,y[0],bank[0],a,stats)
        self.assertEqual(stats['types'],18*13)
        a[0,3,2]+=.00001
        with self.assertRaises(ValueError):
            audit.rational_checks(mat,y[0],bank[0],a,stats)


if __name__=='__main__':
    unittest.main()
