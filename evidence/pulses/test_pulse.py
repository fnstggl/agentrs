"""Exhaustive tiny traces, independent boundary checks and training isolation."""
from itertools import product
import unittest
import numpy as np

from lab.pulse import build,execute,routes,refit
from . import host
from .interface import validate
from .inverse import losses,predictions,refine
from .moments import matrices,features,estimate
from .design import fixed
from .variance import task,choose


class Pulse(unittest.TestCase):
    def test_vm(self):
        words = [list(x) for n in range(5) for x in product([0,1,17,32,49],repeat=n)]
        for k in host.LAWS:
            s = host.site(7,k)
            a = build(k,s['channels'])
            b = np.array([host.energy(s,q) for q in words])
            np.testing.assert_array_equal(execute(a.dump(),words),b)
            np.testing.assert_array_equal([a.run(line+[64])[-1] for line in words],b)
            q = matrices(words,k if k in host.LAWS[3:] else 'Plain')
            np.testing.assert_array_equal(predictions(q,np.array([s['channels']]))[0],b)

    def test_change(self):
        words = [[0,16],[0,48],[0,16,48,1],[0,32,16,0]]
        for r in [(1,2),(2,1)]:
            v = list(range(8,24))
            a,b,c = [routes(r,(1,2),v,w) for w in ('none','sham','cut')]
            self.assertEqual(len(a.ops),len(b.ops))
            self.assertEqual(len(a.ops),len(c.ops))
            self.assertEqual(len({p.dump() for p in (a,b,c)}),3)
            np.testing.assert_array_equal(execute(a.dump(),words),execute(b.dump(),words))
            self.assertFalse(np.array_equal(execute(a.dump(),words),execute(c.dump(),words)))

    def test_integrity(self):
        port = host.sensor(1,'Plain')
        for w in ([0],[-1],[64],[1]*11,[True],(1,)):
            with self.assertRaises(ValueError):
                port(w)
        for w in fixed('coverage'):
            port(w)
        with self.assertRaises(ValueError):
            port([])
        with self.assertRaises(ValueError):
            validate([True])
        with self.assertRaises(ValueError):
            build('Plain',[33]*16)

    def test_symmetry(self):
        x = fixed('passive')
        for k in host.LAWS[3:]:
            s = host.site(11,k)
            v = s['channels']
            reverse = dict(s,channels=[-j for j in v])
            self.assertEqual([host.clean(s,q) for q in x],[host.clean(reverse,q) for q in x])
            signs = np.asarray([v,[-j for j in v]])/32
            q = matrices(x,k)
            np.testing.assert_array_equal(predictions(q,signs)[0],predictions(q,signs)[1])
            e = np.outer(signs[0],signs[0])
            self.assertTrue((signs.mean(0)==0).all() and (e!=0).all())

    def test_profile(self):
        x = fixed('passive')
        for k in host.LAWS[3:]:
            s = host.site(71,k)
            y = np.array([host.clean(s,z) for z in x])
            q = matrices(x,k)
            v = np.array([s['channels'],list(range(7,23))])/32
            e = predictions(q,v)
            u = losses(e,s['sign']*y)
            for i in range(len(e)):
                a,b = refit(e[i]*1024,y)
                self.assertAlmostEqual(u[i],np.square(y-a-b*e[i]).sum()+(b-s['sign'])**2)
            v2,info = refine(q,y*s['sign'],v,3)
            self.assertEqual(6,info['total'])
            err = lambda val:np.std(predictions(q,val)-s['sign']*y,axis=1)
            self.assertTrue((err(v2)<=err(v)+1.e-12).all())

    def test_posterior(self):
        x = fixed('coverage')[:8]
        goals = {k:features(task(),k) for k in host.LAWS[3:]}
        for k in host.LAWS[3:]:
            y = np.array(list(map(host.sensor(700,k),x)))
            self.assertEqual(choose(x,y,goals),choose(x,y,goals))
            mu,f = features(x,k)
            beta = np.linalg.solve(f@f.T+.14**2*np.eye(len(x)),y-mu)
            target = mu+(f@f.T)@beta
            a,b,loss = estimate(x,y,k)
            values = np.einsum('ijk,jk->i',matrices(x,k),a)+b
            np.testing.assert_allclose(values,target,atol=1.e-9)


if __name__=='__main__':
    unittest.main()
