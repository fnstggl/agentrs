"""Mask and channel challenges for the frozen validation reader."""
from itertools import product
import unittest
import numpy as np
import torch

if __package__:
    from . import score_audit as s
else:
    import score_audit as s

p=s.source
torch.set_num_threads(1)


class Validation(unittest.TestCase):
    def test_exposed(self):
        for edges in [((0,1),(1,2)),((0,1),(2,3))]:
            for word in product([1,2],repeat=6):
                if min(word.count(1),word.count(2))<2:
                    continue
                for fill in (False,True):
                    for sign in (0,1):
                        bits=p.simulate(edges,fill,word)
                        value=s.direct([[[0],word],[[sign],[b^sign for b in bits]]])
                        expected={(1,2):int(edges[1][0]==1)} if fill else {}
                        self.assertEqual(value,expected)

    def test_future_isolation(self):
        (x,y),_=p.regenerate(4,1008)
        ref=s.summarize((x,y))
        self.assertTrue(np.array_equal(ref,s.summarize((x[:16],y[:16]))))
        flip=[[1^b for b in r] for r in y]
        self.assertTrue(np.array_equal(ref,s.summarize((x,flip))))
        renamed=[[15-j if j else 0 for j in w] for w in x]
        self.assertTrue(np.array_equal(ref[::-1,::-1],s.summarize((renamed,y))))
        x[17]=x[16]
        y[17][3]^=1
        self.assertTrue(np.array_equal(ref,s.summarize((x,y))))

    def test_recurrence(self):
        f,pairs,_=s.take([p.regenerate(0,i)[0] for i in (1001,1011,1063)])
        start=s.initial(0)
        for d in (0,2):
            scores=s.forward(start,f,pairs,d).numpy()
            ref=s.high_precision(start,f,pairs,d)
            np.testing.assert_allclose(scores,ref,atol=5e-6)
            np.testing.assert_allclose(scores,s.forward(start,f,pairs[:,:,::-1].copy(),d).numpy(),atol=5e-6)
            single=s.forward(start,f[:1],pairs[:1],d).numpy()
            np.testing.assert_allclose(scores[:1],single,atol=5e-6)
        self.assertFalse(np.allclose(s.forward(start,f,pairs,0),s.forward(start,f,pairs,2)))

    def test_score_corruption(self):
        logits=torch.tensor([.75,-.25,-1.25])
        y=np.array([0,1,0])
        metrics=s.report(logits.numpy().astype(float),y)
        recorded=dict(metrics,logits=logits.tolist())
        s.match(logits,y,recorded)
        with self.assertRaisesRegex(ValueError,'statistic'):
            s.match(logits,1-y,recorded)
        recorded['logits'][1]=1.25
        with self.assertRaisesRegex(ValueError,'logits'):
            s.match(logits,y,recorded)


if __name__=='__main__':
    unittest.main()
