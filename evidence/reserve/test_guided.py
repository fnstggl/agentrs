import unittest
import numpy as np
from .practice import example
from .propose import query,predict,recover,search,forecast,proposal
from .rival import solve
from .port import program


class GuidedTest(unittest.TestCase):
    def test_weights(self):
        import torch
        from .train import fitted
        torch.set_num_threads(1)
        x,y = example(190,22)
        data = query(x[:16],y[:16])
        for name,n,depth in [('real',0,2),('real',12,2),('scrambled',12,2),('local',12,0)]:
            weights,_ = recover(0,name,n)
            z = predict(data,weights,depth)
            q = fitted(0,name,n)(torch.tensor(data)[None],depth)[0]
            np.testing.assert_allclose(z,q.detach().numpy(),atol=4e-6,rtol=2e-6)

    def test_proposal(self):
        for i in (9,31):
            x,y = [a[:16] for a in example(191,i)]
            expected = solve(x,y)
            before,d = proposal(x,y,0,'flat')
            self.assertEqual(before['chosen']['jobs'],expected['jobs'])
            self.assertEqual(d['search'],expected['work']['search'])
            self.assertEqual(d['different'],0)
            out,work = proposal(x,y,0,'real')
            self.assertEqual((out,work),proposal(x,y,0,'real'))
            for v in out.values():
                program(v['kind'],v['jobs'])
            if work['moves']:
                self.assertGreater(work['different'],0)
                self.assertNotEqual(work['bank'],d['bank'])

    def test_padding_and_prices(self):
        x,y = example(190,25)
        guide,_ = forecast(1,'real',x[:16],y[:16])
        other,_ = forecast(1,'real',x[:16],[[1-t for t in w]for w in y[:16]])
        np.testing.assert_array_equal(guide,other)
        self.assertRaises(ValueError,search,x[:2],y[:2],np.ones((22,24)),(.5,0,1,3,1))
