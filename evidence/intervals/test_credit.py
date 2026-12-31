"""Guard against future response leakage, pair execution, or batch dependence."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from lab.paired_edits import signals,SHORT,execute,changes
from lab.joint_credit import initialize,describe,K,target,loss
from .lessons import logs,lesson
from .learn import batch


class Credit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = lesson(12222)
        cls.other = lesson(12223)
        cls.x = signals(logs(12222)[:16],SHORT)

    def test_controls(self):
        x,u = batch([self.row,self.other],'live')
        for mode in ('live','blind','separate','shuffled'):
            net = initialize(mode)
            z = net(x)
            torch.testing.assert_close(net(x[:1]),z[:1])
            self.assertEqual(z.shape,(2,256))
            if mode=='blind':
                altered = x.clone()
                altered[...,14:32] = 0
                altered[...,46:] = 0
                self.assertTrue(torch.equal(z,net(altered)))
            if mode=='separate':
                mat = z.reshape(2,16,16)
                torch.testing.assert_close(mat-mat[:,:1,:],(mat-mat[:,:1,:])[:,:,:1].expand_as(mat))
            loss(net,x,u).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_future(self):
        fake = dict(self.row,sites=self.row['sites'],future=None,hits=[0]*256,last=[0]*256)
        a,b = batch([self.row],'live')
        c,d = batch([fake],'live')
        self.assertTrue(torch.equal(a,c))
        self.assertFalse(torch.equal(b,d))
        shuffled = target(self.row,'shuffled')
        self.assertEqual(sorted(b[0].tolist()),sorted(shuffled.tolist()))
        self.assertFalse(np.array_equal(shuffled,b[0].numpy()))

    def test_just_singles(self):
        r = self.row
        seen = []
        def check(v,rows):
            self.assertTrue(((rows!=r['parent']).sum(axis=1)<=1).all())
            seen.append(len(rows))
            return execute(v,rows)
        with patch('lab.joint_credit.execute',check):
            _,marginal,additive = describe(self.x,r['y'],r['parent'],r['sites'],r['ids'])
        self.assertEqual(seen,[1,K,K])
        a,b = (execute(self.x,changes(r['parent'],site,ids)) for site,ids in zip(r['sites'],r['ids']))
        p = execute(self.x,np.array([r['parent']]))[0]
        def err(z):
            return min(np.abs(z-s*np.array(r['y'])).sum() for s in (1,-1))
        for i in range(K*K):
            u,v = a[i//K],b[i%K]
            self.assertEqual(err(u+v-p),additive[i])
            self.assertEqual(err(u)+err(v),marginal[i])
