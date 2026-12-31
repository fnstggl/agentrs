import unittest
import numpy as np
from . import host,guide,grade
from .compile import emit
from .forecast import initialize


class Guided(unittest.TestCase):
    def test_separation(self):
        x=np.random.default_rng(274955).integers(30,size=(150,24))
        for m in (2,3):
            spec=[m,list(range(30))]
            original=emit(spec)
            true=grade.predict(original['raw'],x)
            for edit in ('sham','cut','restore'):
                obj=guide.issue(spec,{},'',edit)
                self.assertEqual(obj['charge'],original['charge'])
                result=grade.predict(obj['raw'],x)
                if edit=='cut':
                    self.assertFalse(np.array_equal(result,true))
                    for row,actual in zip(x,result):
                        state=set()
                        for i,cmd in enumerate(row):
                            a,b=guide.PAIRS[cmd]
                            v=(b,a) in state
                            self.assertEqual(actual[i],int(v))
                            if v:
                                if m==2:
                                    continue
                                state={p for p in state if p[1]!=a}
                            state.add((a,b))
                else:
                    np.testing.assert_array_equal(result,true)
                    self.assertEqual(obj['raw']==original['raw'],edit=='restore')

    def test_prior(self):
        x=np.random.default_rng(456).integers(30,size=(16,24))
        x[:2]=np.arange(2)[:,None]
        y=host.goal_bits([2,list(range(30))],1,x)
        par=initialize(92)
        a,w=guide.offer(x,y,par,'true')
        b,q=guide.offer(x,1-y,par,'true')
        np.testing.assert_array_equal(a,b)
        self.assertEqual(w,q)
        off,_=guide.offer(x,y,par,'disabled')
        self.assertFalse(np.array_equal(a,off))
        live=guide.release(x.tolist(),y.tolist(),par,'true',2,64)
        self.assertIn(live['spec'][0],(2,3))
