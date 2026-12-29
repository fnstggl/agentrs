import unittest
import numpy as np
from abstraction import discover, grouping_loss, patterns, host
from binding import Agent, FORWARD, REVERSE, PAIR, fit, address, MAP
from binding_run import generate, play, PANEL
from decision import joint, rollout
from continual import Library, evaluate
from compose import Parts,features,play as echo

class TestDiscovery(unittest.TestCase):
    def setUp(self):
        self.r=np.random.default_rng(896)
        self.x=self.r.integers(5,size=(96,8))
        self.t=self.r.dirichlet(np.ones(4),size=25)
        self.y=self.r.integers(4,size=96)

    def test_conditional_matches_live(self):
        for model in (None,self.t):
            s=Agent(self.x,model)
            s.see(0,3)
            j=joint(s,[2,5],np.arange(48,96))
            for y in range(4):
                z=Agent(self.x,model)
                z.see(0,3);z.see(5,y)
                np.testing.assert_allclose(j[1,:,y],s.forecast([5])[0,y]*z.forecast(np.arange(48,96)),rtol=1e-8)

    def test_new_pairs(self):
        seed=4594
        r=np.random.default_rng(seed)
        o=r.permutation(len(FORWARD))
        _,u,v,_=generate(seed,32)
        for a in (u,v): self.assertFalse(set(a[2])&set(np.r_[FORWARD[o[:18]],REVERSE[o[:18]]]))
        names=patterns(r,96)
        self.assertEqual(len({(f[:,None]==f).tobytes() for f in names}),96)

    def test_likelihood_marginal(self):
        (x,y),_,_,_=generate(870,2)
        x,y=x[:4],y[:4]
        f,ll=fit(x,y,145,2,6)
        z=0.
        for a,b in zip(x,y):
            s=Agent(a,f,1.)
            for i,v in enumerate(b):
                z+=np.log(s.forecast([i])[0,v])
                s.see(i,int(v))
        self.assertAlmostEqual(ll,z,places=8)

    def test_ledger_only(self):
        # Only legal responses needed. A scoring label can never affect the history.
        u,v=rollout(self.x,self.y[:48],self.t,'answer')
        self.assertTrue(set(v).issubset(range(48)))
        self.assertEqual(len(set(v)),8)
        foil=self.y.copy()
        foil[[i for i in range(96) if i not in v]]=(foil[[i for i in range(96) if i not in v]]+1)%4
        w,a=rollout(self.x,foil,self.t,'answer')
        self.assertEqual(a,v)
        np.testing.assert_array_equal(w,u)

    def test_rebuild_and_erase(self):
        records=[play(self.x,self.y[:PANEL],self.t,.65,cut=cut)[0] for cut in (None,'rebuild','erase')]
        a,b,c=[r[3][0] for r in records]
        np.testing.assert_array_equal(a,b)
        self.assertFalse(np.allclose(a,c))
        np.testing.assert_allclose(c,.25)

    def test_no_score_memory(self):
        lib=Library(145)
        lib.tables.append(self.t)
        lib.w=np.array([.4,.6])
        p=evaluate(lib,self.x[:40],self.y[:8],'stream')
        np.testing.assert_array_equal(p,evaluate(lib,self.x[:40],self.y[:8],'stream'))
        np.testing.assert_array_equal(lib.w,[.4,.6])
        self.assertEqual(lib.steps,0)

    def test_same_under_renaming(self):
        (x,y),_,_,_=host(223,4)
        b=y[:6].copy()
        for i in range(len(b)): b[i]=MAP[i,b[i]]
        p,_=discover(x[:6],y[:6])
        q,_=discover(x[:6],b)
        np.testing.assert_array_equal(p,q)
        pr=list(grouping_loss(x[0],y[0],p,True))
        for z,w in pr: np.testing.assert_allclose(z.sum(1),1.)

    def test_composition_cut(self):
        h=self.r.integers(4,size=(16,32))
        p=features(h)
        q=self.r.permutation(32)
        s=self.r.permutation(32)
        a=Parts(p,q,True)
        b=Parts(features(h[:,s]),np.argsort(s)[q],True)
        for j in range(4):
            a.see(j,int(h[1,q[j]])); b.see(j,int(h[1,q[j]]))
        np.testing.assert_allclose(a.forecast(),b.forecast())
        with self.assertRaises(ValueError): a.see(2,0)
if __name__=='__main__': unittest.main()
