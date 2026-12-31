import unittest
import numpy as np
from lab.terms import build
from lab.condition import execute
from .edits import variants,TOKENS,forecast
from .probe import TEMPLATES,describe
from .ask import setup,exact
from .buyer import entropy


class Inquiry(unittest.TestCase):
    def test_joint(self):
        bank=setup()
        s,p=exact(bank,7)
        self.assertEqual(p.shape,(16,8))
        self.assertGreaterEqual(s.min(),0)
        mass,cond=bank[3]
        w=(mass[:,:,None]*cond[7]).ravel()
        independent=entropy(p).sum(1)-bank[2]@w
        self.assertTrue(np.all(s<=independent+1.e-12))
        self.assertTrue(np.any(s<independent-.01))

    def test_footprint(self):
        x=np.arange(32,dtype=np.int16).reshape(1,4,8)
        rng=np.random.default_rng(28122)
        for a in (np.zeros((18,3),int),rng.integers(-32,33,(18,3))):
            bs,m=variants([a])
            z=forecast(bs,x)
            self.assertEqual(m.sum(),len(set(w.tobytes() for w in bs[0])))
            for j in [0,1,2,14,45,71]:
                candidate=build(bs[0,j].tolist())
                self.assertEqual(len(candidate.ops),14)
                np.testing.assert_array_equal(execute(candidate.dump(),x[0].tolist()),z[0,j])

    def test_no_reply_input(self):
        from .probe import BLIND
        x=np.arange(48,dtype=np.int16).reshape(1,6,8)%36
        def trial(v):
            rng=np.random.default_rng(v)
            bank,mask=variants(rng.integers(-18,19,(1,18,3)))
            info=(bank,mask,np.full((1,len(TOKENS),2),.4),rng.random((1,len(TOKENS))),np.array([0]))
            data,_,_=describe(x,np.full(x.shape,v),TEMPLATES[None,4],info)
            return data[...,:BLIND]
        np.testing.assert_array_equal(trial(0),trial(1))
