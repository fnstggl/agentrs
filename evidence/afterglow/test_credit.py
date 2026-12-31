import unittest
import json
import numpy as np
from . import host,practice_port,port,search,credit as c,train
from .records import canonical


class Credit(unittest.TestCase):
    def test_wrap(self):
        for seed in range(10):
            a=search.pack(host.device(seed,'Trail')[0])
            actions=np.column_stack([np.full(100,seed%8),c.EDITS])
            b=c.compose(a[None],actions[None])[0]
            for i,row in enumerate(b[1:]):
                search.unpack(row)
                self.assertEqual(np.sum(row!=a),(2,1,3)[i//100])
            for j in range(0,100,5):
                self.assertEqual(len(np.unique(b[j+103:j+106],axis=0)),3)

    def test_dynamic(self):
        x=np.random.default_rng(326).integers(8192,size=(40,9,6))
        a=np.array([[search.pack(host.device(g,k)[0]) for k in ('Fade','Trail')]for g in range(40)])
        y=c.simulate(a,x)
        for i in range(40):
            self.assertTrue(np.array_equal(y[i],search.simulate(a[i],x[i]).reshape(2,-1)))

    def test_ledger(self):
        buy=practice_port.open_meters(9,0,2)
        x=np.zeros((2,4,6),int)
        self.assertRaises(ValueError,buy,x)
        x[:,:2]=port.OPEN
        self.assertEqual(buy(x).shape,(2,4,6))
        buy(x)
        self.assertRaises(ValueError,buy,x)

    def test_order(self):
        (f,t,s,_),v=train.batch(91,0)
        before={k:v[k] for k in ('b','x','paid','source','anchor','edits','graphs','features','forecast')}
        self.assertEqual(v['pre'],train.digest(canonical(before)))
        self.assertTrue(np.any(t[2]!=s[2]))
        self.assertEqual(f['pair'].shape,(100,24,119))
        self.assertTrue(np.all(c.choose(c.estimates(c.coefficients(train.empty()),f)['learned'])==0))

    def test_resume(self):
        e,a=train.update(82,0,train.empty())
        saved={k:v.tobytes().hex() for k,v in a.items()}
        b=train.decode(json.loads(canonical(dict(state=saved,stat=e['stat']))))
        left,aa=train.update(82,1,a)
        right,bb=train.update(82,1,b)
        self.assertEqual(left,right)
        self.assertEqual(train.seal(aa),train.seal(bb))
