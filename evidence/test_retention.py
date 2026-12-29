"""Check that retention changes only the funded rescreen on the real path."""
import unittest
from dataclasses import replace
from protect import F,torch,solve,host,r


class Checks(unittest.TestCase):
    def setUp(self):
        g=torch.Generator().manual_seed(43)
        self.bank=(F.A.Bank(torch.randn(1,8,generator=g),torch.tensor([False])),
                   F.E.B.Piece(torch.randn(1,9,generator=g),400))
        self.x=torch.randn(152,5,generator=g)
        self.y=torch.randn(152,generator=g)
        self.pol=F.Explore(torch.tensor([.8,.6]),width=3)

    def episode(self,p,budget=5):
        h=host(self.x,self.y)
        return r.E.research_episode(self.bank,h,budget,None,policy=p)

    def test_screen(self):
        _,ordinary,a=self.episode(self.pol)
        _,held,b=self.episode(replace(self.pol,carry=True))
        _,initial,c=self.episode(replace(self.pol,screen_once=True))
        self.assertEqual(a,b)
        self.assertEqual(a['refreshes'],3)
        self.assertEqual(c['refreshes'],1)
        self.assertEqual(a['fits']-c['fits'],2*61600)
        for key in ('row','forecast','error','selected'):
            for other in (held,initial):
                self.assertEqual([z[key] for z in ordinary[:4]],[z[key] for z in other[:4]])
        self.assertFalse(initial[4]['evicted'])

    def test_prior_replay(self):
        # Retained and ordinary arms must both reconstruct all actions
        # if the row-selector link is severed and the old rows forced.
        for policy in (self.pol,replace(self.pol,carry=True)):
            art,t,s=self.episode(policy)
            ids=tuple(q['row'] for q in t)
            again,u,b=self.episode(replace(policy,force=ids))
            self.assertEqual(s,b)
            self.assertEqual(art.tree,again.tree)
            torch.testing.assert_close(art.ops[1].op.weights,again.ops[1].op.weights,rtol=0,atol=0)
            self.assertEqual([q['forecast'] for q in t],[q['forecast'] for q in u])

if __name__=='__main__':
    unittest.main()
