import unittest
from credit_trial import *


class TestCredit(unittest.TestCase):
    def test_win(self):
        # Future measurements reward the feature shared by the second
        # candidate. Reversing the outcome reverses the learned preference.
        x=torch.tensor([[0.,-1.],[0.,1.]])
        prior=torch.zeros(2)
        error=torch.tensor([[1.],[0.]])
        def learn(e):
            model,_=credit.learn([(x,prior,e)],steps=15)
            return model.weights[1]
        self.assertGreater(learn(error),0.)
        self.assertLess(learn(error.flip(0)),0.)

    def test_features(self):
        gen=torch.Generator().manual_seed(452)
        z=torch.randn((100,12),generator=gen)
        y=torch.randn((12,),generator=gen)
        z[1].zero_()
        pred=torch.randn((100,48),generator=gen)
        lp=torch.zeros(100)
        def trial(v,w):
            loss,a,b=A.fit(v,w,.03)
            return credit.EvidenceRule(weights())(v,w,a,b,pred,loss,lp)
        q=trial(z,y)
        self.assertTrue(torch.isfinite(q).all())
        self.assertTrue(torch.allclose(q,trial(z.flip(1),y.flip(0)),rtol=1.e-4,atol=2.e-4))

    def test_paid_only(self):
        bank=(A.Bank(torch.tensor([[0.,1.,.6,0.,0.,0.,0.,0.]]),torch.tensor([False])),
              F.E.B.Piece(torch.tensor([[0.,1.,1.,0.,1.,1.,0.,1.,-1.]]),100.))
        g=torch.Generator().manual_seed(926)
        x=torch.randn(152,5,generator=g)
        y=torch.randn(152,generator=g)
        def go(w,rule):
            p=F.Explore(torch.tensor([1.,0.]),carry=True,exporter=Quantiles(),inquire=Ask('product'),
                        routing=Repair(Motifs.empty(),True),evidence_rule=rule)
            h=host(x,w)
            res=r.E.research_episode(bank,h,4,None,policy=p)
            return grade(res,h,x,w)
        live=credit.EvidenceRule(weights())
        a=go(y,live)
        z=y.clone()
        z[8:]+=100
        ix=torch.tensor(a['ids'])+8
        z[ix]=y[ix]
        b=go(z,live)
        for k in ['graphs','ids','trace','fits']:
            self.assertEqual(a[k],b[k])
        self.assertNotEqual(a['loss'],b['loss'])
        self.assertNotEqual(a['trace'],go(y,None)['trace'])


if __name__=='__main__':
    unittest.main()
