import unittest
from allocate_live import *
from swm2.v3gpu.branch import Piece
from allocate_train import choose, dev


class AllocationTest(unittest.TestCase):
    def test_frozen(self):
        lock=json.loads((BASE/'allocate_lock.json').read_text())
        self.assertTrue(np.allclose(lock['weights'],choose()['weights'],atol=1.e-12))
        self.assertEqual('next_split',lock['fixed'])
        policy=Allocator(tuple(lock['weights']))
        v=dev()[0][0]
        tie=np.arange(4)
        p=[2,0,3,1]
        d=policy.decide(v,tie)
        self.assertTrue((policy.decide(v[p],tie[p])==d[p]).all())
        self.assertEqual(sum(d),2)
        self.assertEqual(sum(policy.decide(np.zeros_like(v),tie)),2)
        with self.assertRaises(ValueError):
            policy.decide(np.zeros((4,6)),tie)
        with self.assertRaises(ValueError):
            policy.decide(v,[0,1,2,2])

    def test_live(self):
        # Small independent unit fixture. No measured performance in this test.
        bank=(A.Bank(torch.tensor([[0.,1.,.6,0.,0.,0.,0.,0.]]),torch.tensor([False])),
              Piece(torch.tensor([[0.,1.,1.,0.,1.,1.,0.,1.,-1.]]),100.))
        axis=torch.tensor([1.,0.])
        mem=Motifs.empty()
        gen=torch.Generator().manual_seed(242)
        x=torch.randn(152,5,generator=gen)
        y=torch.randn(152,generator=gen)
        h,g,v,d=begin(bank,axis,mem,x,y)
        first=finish(h,g,False)
        self.assertEqual(len(h.y),9)
        early=grade(first,h,x,y)
        z=y.clone()
        z[8:]+=40
        z[first[1][0]['row']+8]=y[first[1][0]['row']+8]
        h2,g2,v2,d2=begin(bank,axis,mem,x,z)
        self.assertEqual((v,d),(v2,d2))
        g2.close()
        h,g,_,_=begin(bank,axis,mem,x,y)
        full=grade(finish(h,g,True),h,x,y)
        reference=episode(bank,axis,x,y,Repair(mem,True))
        self.assertEqual(early['loss'],full['loss'][:2])
        self.assertEqual(early['graphs'],full['graphs'][:2])
        self.assertEqual(full['graphs'][-1],reference['final'])
        for field in ('loss','ids','trace','fits'):
            self.assertEqual(full[field],reference[field])


if __name__=='__main__':
    unittest.main()
