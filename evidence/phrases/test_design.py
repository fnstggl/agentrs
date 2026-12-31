import unittest
import numpy as np
from .acquire import collect,replay
from .design import particles,reply,tour,orders
from .constraints import aligned,infer,verify


class Purchases(unittest.TestCase):
    def test_observed(self):
        ring = tour()
        self.assertEqual(len(set(zip(ring,ring[1:]+ring[:1]))),576)
        for k in ('Line','Flip','Key','Optimal','Suffix'):
            t = collect(21201,k,'resolve')
            self.assertEqual(replay(t,'resolve')['actions'],0)
            if k not in ('Optimal','Suffix'):
                continue
            for n in (4,16,32):
                a,b = aligned(t['x'][:n],t['y'][:n])
                states = infer(a,b)
                mat,law = particles(np.random.default_rng(78),states)
                for z,minimum in zip(mat,law):
                    mode = 'optimal' if minimum else 'suffix'
                    fixed = states[mode]['fixed']
                    mask = fixed!=-1
                    np.testing.assert_array_equal(fixed[mask],z[1:,1:][mask])
                    self.assertTrue((z[1:].sum(1)==12).all())
                u = np.asarray(orders()['uniform'][:4])
                pred = reply(mat,law,u)
                for j in (0,47):
                    mode = 'optimal' if law[j,0] else 'suffix'
                    values = verify(u,np.zeros_like(u),mode,mat[j,1:,1:])[1]
                    np.testing.assert_array_equal(pred[j],values)

    def test_mutation(self):
        t = collect(7112,'Suffix','tour')
        t['log'][31]['before']='invalid'
        self.assertRaisesRegex(ValueError,'precommit',replay,t,'tour')
        t['x'][14][4]=0
        self.assertRaisesRegex(ValueError,'order mismatch',replay,t,'tour')
