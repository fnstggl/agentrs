import unittest
from inquiry_panel import F,A,torch,host,r
from swm2.v3gpu.imagine import revision,Imagine,precise


class Simulation(unittest.TestCase):
    def test_refits(self):
        # Compare the compressed batched rank-one update to independently
        # adding the simulated result and recomputing the full decision.
        gen=torch.Generator().manual_seed(165)
        x=torch.randn(157,8,generator=gen,dtype=torch.float64)
        y=torch.randn(8,generator=gen,dtype=torch.float64)
        u=torch.randn(157,17,generator=gen,dtype=torch.float64)
        v=torch.randn(17,generator=gen,dtype=torch.float64)
        ids=torch.randperm(17,generator=gen)
        lp=torch.randn(157,generator=gen,dtype=torch.float64)
        idx,a,b=revision(x,y,u,ids,v,lp)
        for j,c in enumerate(ids):
            z=torch.cat([x,u[:,c,None]],1)
            yy=torch.cat([y,v[j,None]])
            loss,s,t=A.fit(z,yy,.03)
            pred=s*u+t
            prob=(-loss/max(.005,1.6*float(loss.min())/7)+lp).softmax(0)
            risk=(pred-prob@pred)[:,torch.arange(17)!=c].square().mean(1)
            best=int((risk+loss/9).argmin())
            self.assertEqual(best,int(idx[j]))
            self.assertAlmostEqual(float(a[j]),float(s[best]))
            self.assertAlmostEqual(float(b[j]),float(t[best]))

    def test_actual_branch(self):
        g=torch.Generator().manual_seed(801)
        bank=(A.Bank(torch.randn(1,8,generator=g),torch.tensor([False])),
              F.E.B.Piece(torch.randn(1,9,generator=g),400))
        x=torch.randn(152,5,generator=g)
        y=torch.randn(152,generator=g)
        from inquiry_panel import Ask,future
        hook=Ask('variance',record=True)
        p=F.Explore(torch.tensor([.8,.6]),screen_once=True,inquire=hook,width=8)
        r.E.research_episode(bank,host(x,y),1,None,policy=p)
        event=hook.calls[0]
        _,_,z,u,seen,programs,ops,prior=event
        ids,slope,bias=precise(z,seen,u,y[8:56],prior.log().repeat(len(programs)))
        v=F.render(programs,x[56:],ops)
        res=(slope[:,None]*v[ids]+bias[:,None]-y[56:]).square().mean(1)
        torch.testing.assert_close(res,future(event,y[8:56],x[56:],y[56:])[1],atol=0,rtol=0)

    def test_no_reply(self):
        g=torch.Generator().manual_seed(89)
        bank=(A.Bank(torch.randn(1,8,generator=g),torch.tensor([False])),
              F.E.B.Piece(torch.randn(1,9,generator=g),400))
        x=torch.randn(152,5,generator=g)
        y=torch.randn(152,generator=g)
        def observer(mode):
            hook=Imagine(samples=4,criterion=mode)
            p=F.Explore(torch.tensor([.8,.6]),screen_once=True,inquire=hook,width=4)
            _,tr,_=r.E.research_episode(bank,host(x,y),1,None,policy=p)
            return tr[0]['row'],hook.calls[0]['gain' if mode=='gain' else 'score']
        modes=['gain','conditional']
        original=[observer(k) for k in modes]
        y[8:]=-500
        x[56:]=9999
        for mode,(j,a) in zip(modes,original):
            k,b=observer(mode)
            self.assertEqual(j,k)
            self.assertTrue(torch.equal(a,b))
            self.assertGreater(float(a.std()),0.)

    def test_posterior_value(self):
        # Verify against explicit squared errors for every sampled world.
        g=torch.Generator().manual_seed(95)
        z=torch.randn(42,8,generator=g)
        u=torch.randn(42,9,generator=g)
        y=torch.randn(8,generator=g)
        outcomes=torch.randn(9,generator=g)
        lp=torch.randn(42,generator=g)
        view=torch.randn(42,28,generator=g)
        _,a,b=A.fit(z,y,.03)
        forecast=a*view+b
        post=[]
        c,s,d=precise(z,y,u,outcomes,lp,post)
        post=torch.stack(post)
        q=s[:,None]*view[c]+d[:,None]
        norm=forecast.square().mean(1)
        computed=q.square().mean(1)+post@norm-2*(q*(post@forecast)).mean(1)
        for j in range(9):
            truth=torch.cat([y,outcomes[j,None]])
            base=torch.cat([z,u[:,j,None]],1)
            loss,_,_=A.fit(base,truth,.03)
            other=(-loss/max(.005,1.6*float(loss.min())/7)+lp).softmax(0)
            exact=other@(q[j]-forecast).square().mean(1)
            torch.testing.assert_close(computed[j],exact)


if __name__=='__main__':
    unittest.main()
