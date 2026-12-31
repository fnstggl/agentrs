"""Separate recurrence and perturbation tests for retained evidence."""
import unittest
import numpy as np
if __package__:
    from . import replay_service as audit
else:
    import replay_service as audit


class Service(unittest.TestCase):
    def test_integer(self):
        x=np.array([[1,33,255],[3,6,9],[7,19,144]])
        ranks=[list(range(j,8))+list(range(j)) for j in range(6)]
        seen=[]
        for sticky in (0,1):
            spec=[sticky,ranks]
            z=audit.execute(audit.represent(spec),x)
            np.testing.assert_array_equal(z,audit.tally(spec,x))
            seen.append(z)
        self.assertFalse(np.array_equal(*seen))

    def test_budget(self):
        a=dict(cpu=2.,kib=524288,wall=3.)
        b=dict(cpu=3.,kib=7000,wall=4.)
        self.assertTrue(audit.ok(audit.price([a,b])))
        c=audit.price([a,b,b])
        self.assertFalse(audit.ok(c))
        self.assertTrue(audit.ok(c,20))
        self.assertFalse(audit.ok(dict(c,kib=524289),20))

    def test_previous(self):
        # Zero networks retain only the log-ratio correction. With two
        # equal candidate blocks and uniform observed votes, the explicit
        # binary distribution gives an independent recurrence.
        n=2
        ids=np.repeat([0,1],audit.WIDTH//2)
        routes=ids[None,None,:]+8*np.arange(n)[None,:,None]
        y=np.zeros((1,n,8))
        y[0,:,:2]=.5
        old=np.repeat([.8,.2],audit.WIDTH//2)/(audit.WIDTH//2)
        theta=np.zeros(216)
        erased=audit.mass(theta,routes,y,2,None)
        np.testing.assert_allclose(erased,1/audit.WIDTH)
        warm=audit.mass(theta,routes,y,2,old)
        p=np.sqrt([.8,.2])
        p/=p.sum()
        for _ in range(2):
            p*=(.52/(p+.02))**(.25*np.sqrt(n))
            p/=p.sum()
        np.testing.assert_allclose(warm.reshape(2,-1).sum(1),p,rtol=1e-11)

    def test_corrupt(self):
        tape=dict(g=audit.FIRST,k='Keep',work=dict(draw='pairs',index=0),
                  events=[],x=audit.pairs(0),y=[],sha='')
        with self.assertRaisesRegex(ValueError,'purchase'):
            audit.verify_orders(tape)


if __name__=='__main__':
    unittest.main()
