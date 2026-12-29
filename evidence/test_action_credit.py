import unittest
from action_trial import *


class InterventionTest(unittest.TestCase):
    def test_stream(self):
        a=worlds(ORIGIN_ALLOC,2)
        b=worlds(ORIGIN_ALLOC,2,recipient_seed=366248)
        self.assertTrue(np.array_equal(a[2],b[2]))
        for (x,y),(u,v) in zip(a[0],b[0]):
            self.assertTrue(torch.equal(x,u) and torch.equal(y,v))
        self.assertFalse(torch.equal(a[1][0][0],b[1][0][0]))
        self.assertTrue(torch.equal(b[1][1][0],b[1][2][0]))

    def test_update(self):
        x=torch.zeros(6,2,12)
        x[:,0,1]=1.
        cost=torch.tensor([[.8,.2]]*6)
        self.assertLess(AC.fit(x,cost)[1],0.)
        self.assertGreater(AC.fit(x,cost.flip(1))[1],0.)

    def test_replay(self):
        bank=(A.Bank(torch.tensor([[0.,1.,.6,0.,0.,0.,0.,0.]]),torch.tensor([False])),
              F.E.B.Piece(torch.tensor([[0.,1.,1.,0.,1.,1.,0.,1.,-1.]]),100.))
        g=torch.Generator().manual_seed(472)
        x=torch.randn(152,5,generator=g)
        y=torch.randn(152,generator=g)
        def ask(v,force=()):
            model=dict(correct=dict(policy=[.4]*12),shuffled=dict(policy=[-.5]*12))
            query=Pilot(model)
            h=host(x,v)
            policy=F.Explore(torch.tensor([1.,0.]),routing=Repair(Motifs.empty(),True),carry=True,
                             exporter=Quantiles(),final_refresh=False,force=force,
                             inquire=query,evidence_rule=query.update)
            res=r.E.research_episode(bank,h,1,None,policy=policy)
            return query,grade(res,h,x,v)
        q,a=ask(y)
        alt=q.judge(x,y)
        self.assertAlmostEqual(alt[a['ids'][0]],a['loss'][1],places=5)
        idx=(a['ids'][0]+7)%48
        _,b=ask(y,(idx,))
        self.assertAlmostEqual(alt[idx],b['loss'][1],places=5)
        v=y.clone()
        v[8:]+=20
        v[a['ids'][0]+8]=y[a['ids'][0]+8]
        other,c=ask(v)
        self.assertEqual(q.ids,other.ids)
        self.assertEqual(a['graphs'],c['graphs'])
        self.assertEqual(a['trace'],c['trace'])


if __name__=='__main__':
    unittest.main()
