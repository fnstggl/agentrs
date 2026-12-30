import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import torch
import numpy as np
from . import lessons,tutor,utility


class Inquiry(unittest.TestCase):
    def test_compatibility(self):
        rng=np.random.default_rng(890331)
        for _ in range(6):
            w,y=lessons.prefix(rng)
            p,m=lessons.posterior(w,y)
            x,f=lessons.compatible(p,m,rng,64)
            self.assertTrue((utility.answer(lessons.expand(x),f,w)==y).all())

    def test_permutation(self):
        tutor.configure()
        x,y,z,rec=lessons.lesson(19873,29)
        a,b,c,_=lessons.lesson(19873,29)
        for v,u in zip((x,y,z),(a,b,c)):
            np.testing.assert_array_equal(v,u)
        net=tutor.new(102,'credit')[0].double()
        i=torch.tensor(x,dtype=torch.float64)
        v=torch.tensor(y,dtype=torch.float64)
        e=net(i)-v
        target=25*(e.square().mean()+(e[:,None]-e[None]).square().mean())
        torch.testing.assert_close(net.loss(i,v),target)
        torch.testing.assert_close(net(i).flip(0),net(i.flip(0)))
        self.assertTrue(torch.autograd.gradcheck(lambda u:net.loss(u,v),(i[:].requires_grad_(),),
                    fast_mode=True))
        m=tutor.new(102,'blind')[0].double()
        j=i.detach().clone()
        j[:,utility.TEXT:]=1000
        torch.testing.assert_close(m(i),m(j),atol=0,rtol=0)

    def test_resume(self):
        h=3355
        rng=np.random.default_rng(339535)
        x=rng.random((100,48,tutor.WIDTH),dtype=np.float32)
        def fake(h,b):
            return x,dict(state=str(b))
        with TemporaryDirectory() as tmp,patch.object(tutor,'TMP',Path(tmp)),patch.object(tutor,'read',fake):
            tutor.configure()
            _,full=tutor.train(h,0,200,tutor.restore(h,0)[0])
            raw,rec=tutor.train(h,0,100,tutor.restore(h,0)[0])
            p=tutor.path(h,100)
            p.with_suffix('.pt').write_bytes(raw)
            p.with_suffix('.json').write_text(json.dumps(rec))
            _,end=tutor.train(h,100,200,tutor.restore(h,100)[0])
            self.assertEqual(full['state'],end['state'])
            self.assertEqual(full['digests'],end['digests'])
            self.assertEqual(full['log'],rec['log']+end['log'])


if __name__=='__main__':
    unittest.main()
