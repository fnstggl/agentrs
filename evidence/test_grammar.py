import unittest
from grammar_study import Grammar,F,torch,host,r,Ask,replace
from swm2.v3gpu.grammar import edge_index


class TestGrammar(unittest.TestCase):
    def setUp(self):
        g=torch.Generator().manual_seed(173)
        self.x=torch.randn(152,5,generator=g)
        self.y=torch.randn(152,generator=g)
        self.bank=(F.A.Bank(torch.randn(1,8,generator=g),torch.tensor([False])),
                   F.E.B.Piece(torch.randn(1,9,generator=g),40))

    def test_index(self):
        x=edge_index(5,F.C.Search().shapes)
        values,emit=F.compile_coarse(self.bank,self.x[:9])
        self.assertEqual(len(x),values.shape[1])
        for i in range(0,len(x),23):
            p=emit(i)
            counts=torch.zeros(2,2,2)
            def recurse(t):
                if isinstance(t,int):
                    return
                for u in t[1:]:
                    if isinstance(u,tuple):
                        counts[t[0],u[0],int(p.ops[u[0]].sign<0)]+=1
                        recurse(u)
            recurse(p.tree)
            self.assertTrue(torch.equal(counts.flatten(),x[i]))

    def test_live(self):
        g=Grammar.empty()
        u,n=g.observe(self.bank,self.x[:32],self.y[:32])
        self.assertEqual(n,6720)
        self.assertAlmostEqual(float(u.counts.sum()),1,places=5)
        self.assertEqual(float(g.counts.sum()),0)
        p=F.Explore(torch.tensor([.6,.8]),inquire=Ask('product'),carry=True)
        def act(q):
            a,tr,stats=r.E.research_episode(self.bank,host(self.x,self.y),1,None,policy=q)
            return a.tree,tr[0]['row'],tr[0]['alternative'],stats['fits']
        self.assertEqual(act(p),act(replace(p,grammar=g)))
        self.assertEqual(act(p),act(replace(p,grammar=u,transfer='none')))
        fresh=act(replace(p,grammar=u))
        self.assertNotEqual(act(p)[2],fresh[2])
        self.y[8:]=0
        self.assertEqual(act(replace(p,grammar=u))[1:],fresh[1:])
