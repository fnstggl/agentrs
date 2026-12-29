"""Exercises the production acquisition callback, with no practice files."""
import unittest
from inquiry_panel import F,A,Ask,torch,deploy,replace,host,r,future


class Inquiry(unittest.TestCase):
    def setUp(self):
        g=torch.Generator().manual_seed(131)
        self.bank=(A.Bank(torch.randn(1,8,generator=g),torch.tensor([False])),
                   F.E.B.Piece(torch.randn(1,9,generator=g),400))
        self.x=torch.randn(152,5,generator=g)
        self.y=torch.randn(152,generator=g)
        self.p=F.Explore(torch.tensor([.8,.6]),carry=True)
        self.w=torch.randn(19,generator=g)

    def test_no_future(self):
        p=replace(self.p,inquire=Ask('learned',self.w))
        a=deploy(self.bank,p,self.x,self.y)
        y=self.y.clone()
        y[8:]=20
        for i in a['ids']:
            y[8+i]=self.y[8+i]
        b=deploy(self.bank,p,self.x,y)
        self.assertEqual(a['ids'],b['ids'])
        self.assertEqual(a['forecasts'],b['forecasts'])
        self.assertEqual(a['graph'],b['graph'])
        self.assertNotEqual(a['curve'],b['curve'])

    def test_counterfactual(self):
        # With the final rescreen deliberately disabled at one step,
        # every practice branch must match the actual exported program.
        q=Ask('variance',record=True)
        p=replace(self.p,inquire=q,screen_once=True,width=3)
        r.E.research_episode(self.bank,host(self.x,self.y),1,None,policy=p)
        _,loss=future(q.calls[0],self.y[8:56],self.x[56:],self.y[56:])
        for j in [1,17,40]:
            h=host(self.x,self.y)
            a,_,_=r.E.research_episode(self.bank,h,1,None,policy=replace(p,force=(j,),inquire=None))
            z=r.E.deploy(a,h,None,None,self.x[56:])
            self.assertAlmostEqual(float(loss[j]),float((z-self.y[56:]).square().mean()),places=5)

    def test_path(self):
        a=deploy(self.bank,self.p,self.x,self.y)
        for mode,label in [('variance','active'),('geometry','design')]:
            b=deploy(self.bank,replace(self.p,inquire=Ask(mode)),self.x,self.y)
            c=deploy(self.bank,replace(self.p,design=label),self.x,self.y)
            for k in ['ids','curve','forecasts','graph']:
                self.assertEqual(b[k],c[k])
        d=deploy(self.bank,replace(self.p,inquire=Ask('learned',self.w)),self.x,self.y)
        self.assertNotEqual(a['ids'],d['ids'])
        self.assertEqual(len(set(d['ids'])),4)


if __name__=='__main__':
    unittest.main()
