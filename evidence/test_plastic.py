"""Isolation and behavioral tests for the new episode path. Run from root."""
import unittest
from dataclasses import replace
import torch
from panels import groups,r,P
from swm2.v3gpu import routes as RT, integrate as IM


class Fixed:
    def step(self,s,x,h,policy,t,budget,live):
        mode=torch.full_like(s.b.k,2)
        return mode,torch.full_like(mode,1 if t<2 else -1),None


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g,cls.R,cls.y=groups(954009,1,True)

    def fresh(self,reply=None):
        return P.Study(r.bench(self.g,self.R if reply is None else reply,torch.arange(5)))

    def play(self,env,budget=3,agent=None):
        return r.E.research_episode(agent or Fixed(),env,budget,None,policy='test')

    def test_unpaid_access_and_restore(self):
        env=self.fresh()
        art,t,s=self.play(env)
        self.assertEqual(len(t),2)
        self.assertTrue((env._on.sum(1)==16).all())
        corrupt=self.R.copy()
        corrupt[:,:,8:]=0
        env2=self.fresh(corrupt)
        alt,u,v=self.play(env2)
        torch.testing.assert_close(s.logit,v.logit,rtol=0,atol=0)
        self.assertFalse(hasattr(s.b,'_true'))
        out=r.E.deploy(art,env,None,None,None)
        torch.testing.assert_close(out,r.E.deploy(alt,env2,None,None,None),rtol=0,atol=0)
        cut=replace(art,replacement=art.original)
        self.assertGreater(float((out-r.E.deploy(cut,env,None,None,None)).abs().max()),1e-4)
        torch.testing.assert_close(out,r.E.deploy(replace(cut,replacement=art.replacement),env,None,None,None),rtol=0,atol=0)
        # The new split head is fitted only on its own rows.
        split=replace(art,mode=torch.full_like(art.mode,3))
        z=r.E.deploy(split,env,None,None,None)
        env._y[:,8:]=0
        v=r.E.deploy(split,env,None,None,None)
        torch.testing.assert_close(z[:,:128],v[:,:128],rtol=0,atol=0)

    def test_held_targets_and_replies(self):
        env=self.fresh()
        art,t,s=self.play(env)
        env2=self.fresh(self.R[[3,2,1,4,0]])
        alt,u,v=self.play(env2)
        torch.testing.assert_close(t[0]['forecast'],u[0]['forecast'],rtol=0,atol=0)
        self.assertGreater(float((t[0]['belief']-u[0]['belief']).abs().max()),1e-3)
        self.assertGreater(float((art.replacement-alt.replacement).abs().max()),1e-3)
        self.assertEqual(self.play(self.fresh(),0)[1],[])
        with self.assertRaises(AssertionError):
            env.pay(torch.ones(5,dtype=torch.long),2)

    def test_recurrent_revision(self):
        from swm2.v3gpu import revision
        torch.manual_seed(10)
        agent=Fixed()
        net=IM.Mixer().eval()
        update=revision.Update()
        with torch.no_grad():
            update.out[-1].weight.normal_(0,.1)
        agent.builder=revision.Builder(net,update)
        for cap in (0,1):
            env=self.fresh()
            dist,_,s=self.play(env,cap,agent)
            other=net.finish(s,s.graphs())
            pred=lambda d:r.E.deploy(d,env,None,None,None)
            self.assertEqual(torch.equal(pred(dist),pred(other)),cap==0)
        # Future diagnostic values cannot influence an earlier update.
        x=torch.randn(5,4,9,20)
        y=x.clone()
        y[:,2:]+=3
        self.assertTrue(torch.equal(update(x)[:,:2],update(y)[:,:2]))

    def test_distribution_refit_and_independence(self):
        torch.manual_seed(71)
        a=Fixed()
        a.builder=IM.Mixer().eval()
        env=self.fresh()
        dist,_,s=self.play(env,agent=a)
        ref=r.E.deploy(dist,env,None,None,None)
        torch.testing.assert_close(ref.exp().sum(2),torch.ones_like(ref[:,:,0]))
        # A fresh deployment cannot use mutable training or investigator state.
        with torch.no_grad():
            for p in a.builder.parameters():
                p.zero_()
            s.logit.fill_(float('nan'))
        torch.testing.assert_close(ref,r.E.deploy(dist,env,None,None,None),atol=0,rtol=0)

    def test_routed_fresh_matches_practice(self):
        torch.manual_seed(22)
        a=Fixed()
        a.builder=RT.Ranker()
        env=self.fresh()
        graph,t,s=self.play(env,agent=a)
        self.assertTrue(isinstance(graph,RT.Routed))
        parts=RT.candidates(graph,s.b,s.x,s.y,s.on,s.b.asked)
        for j in range(9):
            # Explicitly challenge every generated width and region.
            ix=torch.tensor([[min(j,4),j]]).expand(5,-1)
            art=replace(graph,index=ix)
            out=r.E.deploy(art,env,None,None,None)
            p=torch.cat((parts[0][1][:,min(j,4),:128],parts[1][1][:,j,128:]),1)
            torch.testing.assert_close(out,p,rtol=3e-4,atol=5e-5)


if __name__=='__main__':
    unittest.main()
