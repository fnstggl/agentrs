import unittest
import numpy as np
import marshal
from survey.memo import update,forecast,store
from survey.train import init
from survey.port import OPEN
from survey.reason import prepare
from survey.links import pairs


class Persistent(unittest.TestCase):
    def test_prefix(self):
        rng=np.random.default_rng(227)
        x=OPEN+[[int(rng.integers(576))]+rng.integers(4,size=12).tolist() for _ in range(30)]
        f=rng.integers(2,size=576)
        for kind in ('run','lag'):
            a,b=pairs(x,kind)
            y=(1+(f[a]!=f[b])).tolist()
            state=None
            for n in (4,8,16,32):
                state,d,_=update(state,x[:n],y[:n])
                _,v=prepare(x[:n],y[:n])
                self.assertEqual([p[0]['code'] for p in d[0]],[p[0]['code'] for p in v[0]])
                for i in (1,2,3):
                    np.testing.assert_array_equal(d[i],v[i])
                state=marshal.loads(store(state))

    def test_repeat(self):
        net=init(3)
        frames=np.random.default_rng(128).integers(-1,2,(3,5,576),dtype=np.int8)
        for m in ('cache','retained','erased'):
            state=None
            for i in range(3):
                log={}
                a,state=forecast(net,frames,m,state,log)
                b,_=forecast(net,frames,'fresh',None,{})
                np.testing.assert_allclose(a,b,rtol=1e-5,atol=2e-6)
                if i>0:
                    self.assertEqual(log['old']>0,m!='erased')
                frames[0,0,0]+=1
                state=marshal.loads(store(state)) if state else None
