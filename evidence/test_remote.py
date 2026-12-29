"""Intervention tests on the same live path as the offer experiment."""
import unittest
from remote import torch,F,r,host,replace


class Remote(unittest.TestCase):
    def setUp(self):
        g=torch.Generator().manual_seed(201)
        self.bank=(F.A.Bank(torch.randn(1,8,generator=g),torch.tensor([False])),
                   F.E.B.Piece(torch.randn(1,9,generator=g),400))
        self.x=torch.randn(152,5,generator=g)
        self.y=torch.randn(152,generator=g)
        self.p=F.Explore(torch.tensor([.8,.6]),width=4,design='remote',carry=True)

    def episode(self,p,y):
        h=host(self.x,y)
        _,tr,s=r.E.research_episode(self.bank,h,4,None,policy=p)
        return [z['row'] for z in tr],tr,s

    def test_frozen(self):
        other=self.y.clone()
        other[8:]*=-2
        for k in ['frozen_remote','design']:
            p=replace(self.p,design=k)
            self.assertEqual(self.episode(p,self.y)[0],self.episode(p,other)[0])

    def test_score(self):
        z,emit=F.compile_coarse(self.bank,self.x[:56])
        a=F.A.fit(z[:,:,:8],self.y[:8],.03)[0]
        kept=a.amin(0).topk(4,largest=False).indices.tolist()
        p=[emit(i) for i in kept]
        delta,weights=F.edits(self.p)
        values=F.render(p,self.x[:56],F.E.move(self.bank[1],delta))
        loss,scale,shift=F.A.fit(values[:,:8],self.y[:8],.03)
        prob=(weights.repeat(4).log()-loss/max(.005,1.6*float(loss.min())/6)).softmax(0).double()
        pred=(scale*values[:,8:]+shift).double()
        diff=pred-prob@pred
        scores=[]
        for j in range(48):
            c=(prob*diff[:,j])@diff
            scores.append(float((c[:j].square().sum()+c[j+1:].square().sum())/(c[j]+.001)))
        ids,tr,s=self.episode(self.p,self.y)
        self.assertEqual(ids[0],scores.index(max(scores)))
        self.assertEqual(s['fits'],2*61600+5*4*125)
        y=self.y.clone()
        y[8:]=123.
        for j in ids:
            y[j+8]=self.y[j+8]
        self.assertEqual(ids,self.episode(self.p,y)[0])

if __name__=='__main__':
    unittest.main()
