from compact_trial import *
import unittest
from swm2.v3gpu.compact import compress


class Compress(unittest.TestCase):
    def test_projection(self):
        g=torch.Generator().manual_seed(1)
        x=torch.randn(115,29,generator=g)
        p=torch.randn(115,generator=g).softmax(0)
        chosen=[]
        for i in compress(x,p,8):
            trial=(x+x[chosen].sum(0))/(len(chosen)+1)
            self.assertEqual(i,int((trial-p@x).square().mean(1).argmin()))
            chosen.append(i)

    def test_intervention(self):
        g=torch.Generator().manual_seed(17)
        x=torch.randn(152,5,generator=g)
        y=torch.randn(152,generator=g)
        bank=(A.Bank(torch.randn(1,8,generator=g),torch.tensor([False])),
              F.E.B.Piece(torch.randn(1,9,generator=g),50))
        axis=torch.tensor([.8,.6])
        f=F.Explore(axis,carry=True,inquire=Ask('product'))
        def episode(p):
            h=host(x,y)
            m,tr,_=r.E.research_episode(bank,h,2,None,policy=p)
            return h,m,[(v['row'],v['forecast'],v['error']) for v in tr]
        hook=Export()
        h,a,t=episode(replace(f,exporter=hook))
        h0,b,t0=episode(f)
        self.assertEqual(t,t0)
        infer=lambda m,env:r.E.deploy(m,env,None,None,x[56:])
        self.assertTrue(torch.equal(infer(hook.history[-1][0]['single'],h),infer(b,h0)))
        avg=torch.stack([infer(q,h) for q in a.programs]).mean(0)
        self.assertTrue(torch.equal(avg,infer(a,h)))
        saved=h.y.clone()
        h.y=-saved
        self.assertTrue(torch.allclose(infer(a,h),-avg))
        h.y=saved
        self.assertTrue(torch.equal(infer(a,h),avg))
        # Change unbought outcomes. The same observations and export IDs must survive.
        seen=[8+j[0] for j in t]
        y[[i for i in range(8,len(y)) if i not in seen]]=300
        x[56:]=-1000
        again=Export()
        _,_,t2=episode(replace(f,exporter=again))
        self.assertEqual(t,t2)
        self.assertEqual([z[1] for z in hook.history],[z[1] for z in again.history])
