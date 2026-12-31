import unittest
import numpy as np
import torch
from . import compose as c
from .simple import askbit
from lab.aliases import execute
from lab.graph import Program
from lab.alias_writer import Writer


class Check(unittest.TestCase):
    def test_expand(self):
        rng = np.random.default_rng(837373)
        ids = [0,1247399]+list(rng.integers(c.pooled.N,size=18))
        w = np.zeros(c.pooled.N)
        w[ids] = np.arange(1,21)/210
        a = c.pooled.rules()[ids]
        x = np.arange(4096)[:,None,None]
        z = (((a>>12)&x)==(a&4095)).any(2).astype(float)
        truth = (2*z-1)@w[ids]
        exact = c.features(torch.arange(4096)).double().numpy().T@truth/4096
        np.testing.assert_allclose(c.average(w),exact,atol=1e-12)

    def test_deploy(self):
        words = [askbit(i,False) for i in range(4096)]
        full = c.features(torch.arange(4096)).long().numpy()
        for w in ([0]*79,[80]*79,[-80]*79,np.random.default_rng(100).integers(-80,81,79).tolist()):
            for k in (2,3):
                sizes = []
                for e in ('intact','cut','sham'):
                    raw = c.encode(k,w,e)
                    p = Program.load(raw)
                    sizes.append((len(p.ops),sum(len(node[2]) for node in p.ops if node[0]=='gather')))
                    pred = execute(raw,words)
                    z = full@(w[:13]+[0]*66 if e=='cut' else w)
                    np.testing.assert_array_equal(pred,z>0)
                self.assertEqual(len(set(sizes)),1)

    def test_writer(self):
        torch.manual_seed(8382)
        w = Writer()
        x = torch.randn(2,79,2)
        np.testing.assert_allclose(w(x).detach()[0],w(x[:1]).detach()[0],atol=1e-6)
        perm = torch.randperm(12).tolist()
        idx = [0]+[1+j for j in perm]+[13+c.PAIRS.index(tuple(sorted((perm[i],perm[j])))) for i,j in c.PAIRS]
        np.testing.assert_allclose(w(x[:,idx]).detach(),w(x).detach()[:,idx],atol=1e-6)
