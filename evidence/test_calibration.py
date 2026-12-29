import unittest
from allocate_live import *
from swm2.v3gpu.calibration import Calibration,observe


class CalibrationTest(unittest.TestCase):
    def test_prior_changes_ranking(self):
        p=torch.tensor([.1,.9,0.])
        a=torch.tensor([[1.],[2.],[1.]])
        b=torch.zeros_like(a)
        small=Calibration.fit([torch.zeros(2),torch.zeros(2)])
        large=Calibration.fit([torch.tensor([np.log(2.),0.])]*2)
        for model,winner in [(small,0),(large,1)]:
            new=model.condition(p,a,b)
            self.assertEqual(int(new.argmax()),winner)
            self.assertAlmostEqual(float(new.sum()),1.,places=6)
            self.assertEqual(float(new[-1]),0.)
            self.assertTrue(torch.allclose(new,model.condition(p,-a,b)))
        with self.assertRaises(ValueError):
            Calibration.fit([torch.zeros(2)])

    def test_shared_fit(self):
        bank=(A.Bank(torch.tensor([[0.,1.,.6,0.,0.,0.,0.,0.]]),torch.tensor([False])),
              F.E.B.Piece(torch.tensor([[0.,1.,1.,0.,1.,1.,0.,1.,-1.]]),100.))
        g=torch.Generator().manual_seed(51)
        tasks=[(torch.randn(48,4,generator=g),torch.randn(48,generator=g)) for _ in range(2)]
        base=Motifs.empty()
        for x,y in tasks:
            base,_=base.observe(bank,x,y)
        m,samples=observe(bank,tasks)
        self.assertTrue(torch.equal(base.counts,m.counts))
        self.assertEqual(len(samples),2)
        self.assertTrue(torch.isfinite(Calibration.fit(samples).center).all())

    def test_timing_changes_only_last_choice(self):
        # No direct use of the graded panel.
        bank=(A.Bank(torch.tensor([[0.,1.,.6,0.,0.,0.,0.,0.]]),torch.tensor([False])),
              F.E.B.Piece(torch.tensor([[0.,1.,1.,0.,1.,1.,0.,1.,-1.]]),100.))
        g=torch.Generator().manual_seed(51)
        x=torch.randn(152,5,generator=g)
        y=torch.randn(152,generator=g)
        p=F.Explore(torch.tensor([1.,0.]),carry=True,exporter=Quantiles(),inquire=Ask('product'),
                    routing=Repair(Motifs.empty(),True))
        def first(q):
            _,tr,s=r.E.research_episode(bank,host(x,y),4,None,policy=q)
            self.assertEqual(s['fits'],284192)
            self.assertEqual(s['refreshes'],2)
            return [(v['row'],v['forecast'],v['alternative'],v['error']) for v in tr[:3]]
        self.assertEqual(first(p),first(replace(p,refresh=3,final_refresh=False)))


if __name__=='__main__':
    unittest.main()
