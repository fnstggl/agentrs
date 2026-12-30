import io
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
import numpy as np
import torch
from . import teach
from .practice import batch,episode,practice_prior


class Test(unittest.TestCase):
    def setUp(self):
        teach.configure()

    def test_open(self):
        self.assertEqual(practice_prior().shape,(26244,97))
        w,r,q,y=episode(64150,6)
        self.assertTrue((y[:,:12]>=y[:,12:24]).all())
        self.assertTrue((y[:,:12]-y[:,12:24]<=1).all())
        x,stat=batch(64150,6)
        self.assertTrue(min(stat['bank'])>=1)

    def test_resume(self):
        h=79103
        models,prior=teach.restore(h,0)
        _,full=teach.train(h,77,82,models)
        first,_=teach.restore(h,0)
        raw,note=teach.train(h,77,80,first)
        with TemporaryDirectory() as tmp:
            real=teach.TMP
            try:
                teach.TMP=Path(tmp)
                p=teach.path(h,80)
                p.with_suffix('.pt').write_bytes(raw)
                p.with_suffix('.json').write_bytes(teach.canonical(note))
                second,prev=teach.restore(h,80)
                _,end=teach.train(h,80,82,second)
            finally:
                teach.TMP=real
        self.assertEqual(full['digests'],end['digests'])
        self.assertEqual(full['log'],note['log']+end['log'])
        self.assertEqual(full['state'],end['state'])

    def test_gradient_permutation(self):
        h=788331
        m,opt=teach.init(h)
        m.double()
        a,b,x,y=map(torch.from_numpy,batch(h,1)[0])
        a,b,y=a.double(),b.double(),y.double()
        loss=m.loss(a,b,x,y,hard=False)
        loss.backward()
        p=m.place.weight
        self.assertGreater(p.grad.abs().max().item(),1.e-6)
        u,v=map(int,np.unravel_index(p.grad.abs().argmax().item(),p.shape))
        step=1e-5
        with torch.no_grad():
            old=p[u,v].item()
            p[u,v]=old+step
            above=m.loss(a,b,x,y,hard=False)
            p[u,v]=old-step
            below=m.loss(a,b,x,y,hard=False)
            p[u,v]=old
            self.assertAlmostEqual(p.grad[u,v].item(),float((above-below)/(2*step)),places=7)
            ids=torch.randperm(96)
            out=m(a,b)
            alt=m(a[:,ids],b[:,ids][:,:,ids])
            for t,z in zip(out,alt):
                torch.testing.assert_close(t[:,ids],z,atol=1e-12,rtol=0.)
            q,_=m.predict(a[:1],b[:1],x[:1])
            torch.testing.assert_close(q,m.predict(a,b,x)[0][:1])


if __name__=='__main__':
    unittest.main()
