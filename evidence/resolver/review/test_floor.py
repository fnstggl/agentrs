"""Small controls for the population diagnostic. No installations or held goals."""
import unittest
import numpy as np
from lab.resolver import build, refit
from lab.graph import Program
from resolver.population import gram as shared_gram
if __package__:
    from . import floor as f
else:
    import floor as f


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native=f.lib()
        cls.K=f.gram()

    def test_gram(self):
        np.testing.assert_allclose(self.K,shared_gram(),rtol=0.,atol=2.e-15)

    def test_two_cells(self):
        # 60 masks in each group. Both bits equal for one mask. Independent
        # path resampling between calls, with known binomial multiplicities.
        z=np.repeat(np.array([0,3],np.uint32),60)
        a=np.zeros((f.H,f.N),np.uint64)
        self.native.prefix16(z.ctypes.data,a.ctypes.data)
        den=f.N**3*3**16
        self.assertEqual(int(a.sum()),den)
        self.assertEqual(int(a[4:].sum()),0)
        for q in range(4):
            ones=q.bit_count()
            numer=[1,3,3,1]
            expected=sum(numer[k]*k**ones*(3-k)**(2-ones)*k for k in range(4))
            self.assertEqual(int(a[q,60:].sum())*8*27,expected*den)

    def test_independent_histogram(self):
        x=f.fixed('coverage')
        z=f.codes(x)
        # Fixture with independently rotated selection indexes.
        y=np.array([sum(int(z[base+(j*29)%3*37]>>j&1)<<j for j in range(31))
                    for base in [1,121]],np.uint32)
        v,loss,numbers,_=f.evaluate(self.native,z,y,self.K)
        for t in range(2):
            # Ordered triples directly. Eliminate histories with an impossible
            # report by a Boolean mask, then multiply the other likelihoods.
            off=1+t*120
            bad=z[off:off+120]^y[t]
            ii,jj,kk=np.nonzero((bad[:,None,None]&bad[None,:,None]&bad[None,None,:])==0)
            triples=np.column_stack((ii,jj,kk))
            self.assertEqual(int(((ii<=jj)&(jj<=kk)).sum()),numbers[t,t+2])
            w=np.ones(len(ii))
            for j in range(31):
                w*=1-((bad[triples]>>j)&1).mean(axis=1)
            w/=w.sum()
            truth=f.IDS[triples+off]
            norm=self.K[truth[:,:,None],truth[:,None,:]].mean(axis=(1,2))
            cross=self.K[truth[:,:,None],v[t]].mean(axis=(1,2))
            expect=w@(norm-2*cross)+self.K[np.ix_(v[t],v[t])].mean()
            self.assertAlmostEqual(expect,loss[t,t+2],places=10)
            rules=[['Revise' if j>=1024 else 'Choose',[k for k in range(10) if j>>k&1]]
                   for j in v[t].tolist()]
            p=Program.load(build(rules).dump())
            for word in x+[list(range(18)),[1,2,0,5,4,3]*2]:
                self.assertEqual(p.run(word+[20])[-1],sum(f.flag(j,word) for j in v[t]))
            for bit in (0,1):
                self.assertEqual(refit(x,[bit]+31*[0]),refit(x[:16],[bit]+15*[1]))


if __name__=='__main__':
    unittest.main()
