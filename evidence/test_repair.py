import unittest
from motif_trial import *
from swm2.v3gpu.repair import Repair,single_error,cover


class TestRepair(unittest.TestCase):
    def test_deletion(self):
        gen=torch.Generator().manual_seed(5)
        for n in (8,12):
            z=torch.randn(50,n,generator=gen,dtype=torch.float64)
            z[1]=1.
            z[0,1:]=0.
            y=torch.randn(n,generator=gen,dtype=torch.float64)
            exact=[]
            for j in range(n):
                mask=torch.arange(n)!=j
                exact.append(A.fit(z[:,mask],y[mask],.03)[0])
            got=single_error(z,y,*A.fit(z,y,.03))
            torch.testing.assert_close(got,torch.stack(exact).amin(0),atol=1e-10,rtol=1e-10)

    def test_counts(self):
        self.assertEqual(len(torch.unique(cover(),dim=0)),48)
        g=torch.Generator().manual_seed(16)
        bank=(A.Bank(torch.randn(1,8,generator=g),torch.tensor([False])),
              F.E.B.Piece(torch.randn(1,9,generator=g),40))
        a=torch.randn(8,5,generator=g)
        b=torch.randn(8,generator=g)
        m=Motifs.empty()
        for k in (True,False):
            f,emit,bias=Repair(m,k).prepare(bank,5)
            score,cost=f(a,b)
            self.assertEqual(cost,132096)
            self.assertEqual(len(score),107520)
            self.assertTrue(torch.isfinite(score).all())
