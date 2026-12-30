import unittest
from itertools import islice
import numpy as np
from . import tags, trace, traffic, weave, tagreport, read_tags
from .program import value

class Replay(unittest.TestCase):
    def test_language(self):
        for counts in [weave.flat,*weave.prior()]:
            for k in range(1,5):
                codes,w=weave.grammar(k,counts)
                self.assertAlmostEqual(float(w.sum()),1)
                np.testing.assert_array_equal(codes,read_tags._codes(k))
        self.assertFalse(np.array_equal(weave.grammar(3,weave.prior()[0])[1],weave.grammar(3,weave.flat)[1]))

    def test_past_independent_of_counterfactual_reply(self):
        raw,Y,first=traffic.episode('invalidate',50)
        v=tags.View(raw)
        def prefix(flip):
            paid=[]
            def read(i):
                paid.append(i)
                return int(Y[i])^int(flip and len(paid)==17)
            return list(islice(trace.path(v,first,read),10))
        a,b=prefix(False),prefix(True)
        self.assertEqual(a[:8],b[:8])
        for field in ('tree','prob','next_id','rows'):
            self.assertEqual(a[8][field],b[8][field])
        self.assertTrue(a[8]['ruled_out'])
        self.assertFalse(b[8]['ruled_out'])
        self.assertNotEqual(a[9]['tree'],b[9]['tree'])
        for q in (a,b):
            ix=q[8]['next_id']
            self.assertEqual(value(q[9]['tree'],v.all[ix:ix+1])[0],q[8]['observation'])

    def test_naming(self):
        x,y,first=traffic.episode('forward',50)
        v=tags.View(x)
        tx=np.array([43,-18,52,17])[x]
        other=tags.View(tx)
        np.testing.assert_array_equal(v.all,other.all)
        r=tagreport.read('v2')[0]
        seq=trace.replay(r,v,x)
        self.assertEqual(seq,trace.replay(r,other,tx))
        self.assertTrue(seq[2]['ruled_out'])
        self.assertEqual(seq[8]['tree'],seq[-1]['tree'])

    def test_all_steps(self):
        for r,log in zip(tagreport.read('v2'),tagreport.read('trace'),strict=True):
            self.assertEqual((r['seed'],r['kind']),(log['seed'],log['kind']))
            self.assertEqual(r['trees']['weave'],log['steps'][8]['tree'])
            self.assertEqual(r['trees']['weave_32'],log['steps'][-1]['tree'])
            for j,step in enumerate(log['steps'][:-1],8):
                self.assertEqual(r['ids'][j],step['next_id'])
                self.assertEqual(r['y'][j],step['observation'])
                self.assertEqual(step['after'],log['steps'][j-7]['rows'])
