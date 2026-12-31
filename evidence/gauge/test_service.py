import unittest
import torch
from .induce import Inducer,evidence
from .service import running,exchange
from .records import read,FIRST


class Retention(unittest.TestCase):
    def test_prefixes(self):
        for b in ('info','horizon'):
            t=read('tapes-'+b)[FIRST,'Filter']
            state={}
            for n in (4,8,16,32):
                a=t['x'][:n]
                y=t['y'][:n]
                updated=running(a,y,state)
                expected=evidence(torch.tensor([a]),torch.tensor([y]))
                self.assertTrue(torch.equal(updated,expected))
            with self.assertRaises((ValueError,AssertionError)):
                running(a,y,state)

    @torch.no_grad()
    def test_cache_and_erase(self):
        torch.manual_seed(173)
        net=Inducer()
        data=torch.zeros(1,9,2,23)
        for m in ('retained','erased','memo'):
            state={}
            _,saved=exchange(net,data,state,m)
            self.assertEqual(saved,17 if m=='memo' else 0)
            new=data.clone()
            new[0,0,0,2]=1
            value,saved=exchange(net,new,state,m)
            self.assertEqual(saved,0 if m=='erased' else 17)
            self.assertEqual(bool(state),m!='erased')
            torch.testing.assert_close(value,net(new),atol=1e-5,rtol=1e-5)
