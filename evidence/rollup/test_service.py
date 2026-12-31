import unittest
import json
import numpy as np
from lab.context_credit import observations
from lab.rollup import trace
from .service import run,request
from .trial import freeze


class Cache(unittest.TestCase):
    def test_cutoffs(self):
        x = observations(223778)
        y = trace(['delta',4],np.asarray(x))
        y[16:] *= -1
        selected = dict(direct=freeze(['delta',4]))
        tape = dict(x=x,y=y.tolist())
        q = request(1401,16)
        bills = ({},{'generate':[.01,.02],'check':[.001,.002]})
        def call(mode,n,s):
            return run(n,'direct',mode,tape,q,selected,bills,s)
        start,state,_,first = call('increment',16,None)
        self.assertEqual(first['sign'],1)
        self.assertEqual(json.loads(state)[1],16)
        _,blank,_,_ = call('cache',16,None)
        a,_,inc,record = call('increment',32,state)
        b,_,full,other = call('cache',32,blank)
        c,_,again,last = call('rebuild',32,None)
        self.assertEqual(record['from_row'],16)
        self.assertEqual(other['from_row'],0)
        self.assertEqual(record['errors'],last['errors'])
        self.assertEqual(record['sign'],other['sign'])
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(b,c)
        self.assertGreater(again['selection'][0],full['selection'][0])
        self.assertEqual(inc['selection'],full['selection'])
        self.assertEqual(first['errors'][0],0)
        self.assertGreater(min(record['errors']),0)
        self.assertEqual(start.shape,(64,13))
