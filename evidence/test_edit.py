import unittest
import torch
from edit_study import generator,host,r,key,E
from swm2.v3gpu import refine as F, assembly as A, branch as B, combine as C


class Test(unittest.TestCase):
    def setUp(self):
        rng=torch.Generator().manual_seed(1)
        self.bank=(A.Bank(torch.randn(1,8,generator=rng),torch.tensor([True])),
                   B.Piece(torch.randn(1,9,generator=rng),80.))
        self.x=torch.randn(152,5,generator=rng)
        self.y=torch.randn(152,generator=rng)
        self.v=torch.tensor([.6,.8])

    def test_shapes(self):
        _,emit=F.compile_coarse(self.bank,self.x[:10])
        progs=[emit(k) for k in range(0,8800,127)]
        bank=E.move(self.bank[1],E.along(self.v))
        z=F.render(progs,self.x[:10],bank)
        for i,p in enumerate(progs):
            for j in [0,3,6]:
                op=F.CV.Oriented(bank.take(j),p.ops[1].sign)
                q=C.Program(p.tree,(p.ops[0],op),p.ridge)
                torch.testing.assert_close(C.evaluate(q,self.x[:10]),z[i*7+j],atol=2e-6,rtol=2e-5)

    def test_no_leak(self):
        def act(x,y,policy):
            h=host(x,y)
            p,t,s=r.E.research_episode(self.bank,h,4,None,policy=policy)
            return key(p),[(q['row'],q['forecast']) for q in t],s
        pol=F.Explore(self.v)
        a,trace,s=act(self.x,self.y,pol)
        assert s['fits']==2*61600+5*4000
        blind=self.y.clone()
        blind[8:]=82
        for j,_ in trace:
            blind[j+8]=self.y[j+8]
        x=self.x.clone()
        x[56:]+=100
        self.assertEqual((a,trace,s),act(x,blind,pol))
        self.assertEqual(act(x,blind,F.Explore(self.v,'uniform')),act(x,blind,F.Explore(-self.v,'uniform')))
        with self.assertRaises(ValueError):
            act(x,blind,F.Explore(self.v,force=(0,1,1,2)))

    def test_orthogonal(self):
        for k in range(24):
            y=torch.zeros(24)
            y[k]=100
            self.assertGreater(abs(E.Memory(y).direction()@E.rays()[k]),.99999)

if __name__=='__main__':
    unittest.main()
