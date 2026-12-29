"""Exercise actual practice and fresh-deployment dispatch with isolated hosts."""
import unittest
import numpy as np
import torch

from probe_study import A, B, C, r, P, CV, task, switched, practice, path


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.op=B.Piece(torch.tensor([[.02,1.,.26,0.,.95,1.,0.,1.,-1.]]),72.)
        self.g=switched(np.random.default_rng(121),False)
        self.mem=P.start(self.op,8231)
        self.seed=9083

    def run_one(self,h,policy):
        return r.E.research_episode(self.mem,h,8,None,policy=policy)

    def test_noninterference(self):
        h=practice(self.seed,self.g,'adaptive',0)
        p,tr,_=self.run_one(h,P.Probe())
        ids=tuple(z['row'] for z in tr)
        self.assertEqual(len(set(ids)),8)
        self.assertEqual(p.seen,24)
        fresh=practice(self.seed,self.g,'adaptive',0)
        buy=fresh.reveal
        def only_allowed(i):
            if i not in ids:
                raise AssertionError('unpaid')
            return buy(i)
        fresh.reveal=only_allowed
        p2,tr2,_=self.run_one(fresh,P.Probe())
        self.assertEqual(tr,tr2)
        torch.testing.assert_close(p.evidence,p2.evidence)
        self.assertEqual(float(self.mem.evidence.abs().sum()),0)
        with self.assertRaises(ValueError):
            self.run_one(practice(self.seed,self.g,'adaptive',0),P.Probe(forced=(0,)*8))

    def test_precommit_and_reply(self):
        h=practice(self.seed,self.g,'adaptive',0)
        _,a,_=self.run_one(h,P.Probe())
        alt=practice(self.seed,self.g,'adaptive',0)
        alt.reveal=practice(self.seed+2,self.g,'adaptive',0).reveal
        _,b,_=self.run_one(alt,P.Probe())
        self.assertEqual(a[0]['row'],b[0]['row'])
        self.assertEqual(a[0]['pred'],b[0]['pred'])
        self.assertNotEqual(a[0]['residual'],b[0]['residual'])
        self.assertNotEqual([x['row'] for x in a],[x['row'] for x in b])

    def test_new_support_and_restore(self):
        p,log,_=path(self.seed,self.g,self.mem,'adaptive',2)
        ids=[a['ids'] for a in log]
        q,_,_=path(self.seed,self.g,self.mem,'adaptive',2,ids)
        z,_,_=path(self.seed,self.g,self.mem,'adaptive',2,ids,True)
        torch.testing.assert_close(p[-1].weights,q[-1].weights,atol=0,rtol=0)
        self.assertFalse(torch.equal(z[-1].weights,p[-1].weights))
        x,y,_=task(2869,self.g,5,4,152)
        h=A.Host(x[:32],y[:32],x[:0],None)
        ops=(B.Piece(self.op.weights*.2,1.),p[-1])
        art,_,_=r.E.research_episode(ops,h,0,None,policy=CV.conventions(ops))
        pred=r.E.deploy(art,h,None,None,x[56:])
        self.assertTrue(torch.isfinite(pred).all())
        self.assertEqual(pred.shape,(96,))


if __name__=='__main__':
    unittest.main()
