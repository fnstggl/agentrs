"""Disjoint synthetic cases. Compare the intervention paths with scalar programs."""
import unittest
import numpy as np
from lab.paired_edits import (SHORT,K,SITES,changes,signals,evaluate,execute,select,
                              options,joint,seed,WIRES,FIXED)
from lab.intervals import trace
from lab.interval_fit import decode
from lab.rollup import orientation
from work.route import digest,canonical
from .lessons import logs,lesson
from .small import investigate


class Pairs(unittest.TestCase):
    def setUp(self):
        self.i = 12037
        self.x = logs(self.i)[:16]
        port = investigate(self.i)
        self.y = np.array([port(t) for t in self.x.tolist()])
        self.data = signals(self.x,SHORT)

    def test_execute(self):
        self.assertEqual(SHORT,105)
        rng = np.random.default_rng(10)
        for wire in WIRES:
            rows = np.array([[*rng.integers(SHORT,size=4),*wire] for _ in range(7)])
            z = execute(self.data,rows)
            cost = evaluate(self.data,self.y,rows)
            for a,b,c in zip(rows,z,cost):
                v = trace(decode(a),self.x)
                np.testing.assert_array_equal(v,b)
                np.testing.assert_array_equal(orientation(v,self.y)[1],c)

    def test_signals(self):
        rng = np.random.default_rng(38)
        p,loss,_ = seed(self.data,self.y)
        self.assertLessEqual(loss,select(evaluate(self.data,self.y,FIXED))[1])
        for site in range(4):
            ids,info = options(self.data,self.y,p,site,rng)
            self.assertEqual(len({self.data[i].tobytes() for i in [p[site],*ids]}),K+1)
            rows = changes(p,site,ids)
            self.assertGreaterEqual(evaluate(self.data,self.y,rows).min(),info['loss'])
        for a,b in SITES:
            q = joint(p,(a,b),(ids,ids[::-1]))
            self.assertEqual(len(q),K*K)
            np.testing.assert_array_equal(q[18,[a,b]],[ids[1],ids[-3]])

    def test_forecasts(self):
        a = lesson(self.i)
        pre = {k:v for k,v in a.items() if k not in ('last','hits','before','future')}
        self.assertEqual(a['before'],digest(canonical(pre)))
        rows = joint(a['parent'],a['sites'],a['ids'])
        predictions = []
        for row in rows:
            tree = decode(row)
            sign = orientation(trace(tree,self.x),self.y)[0]
            predictions.append(sign*trace(tree,logs(self.i)[16:]))
        self.assertEqual(digest(np.array(predictions,dtype='<i2').tobytes()),a['forecast'])
        hit = np.array(predictions)==np.array(a['future'])
        self.assertEqual(hit.sum((1,2)).tolist(),a['hits'])
        self.assertEqual(hit[:,:,-1].sum(1).tolist(),a['last'])

    def test_budget(self):
        x = logs(self.i)
        port = investigate(self.i)
        with self.assertRaises(ValueError):
            port(x[3].tolist())
        for lot in x.tolist():
            port(lot)
        with self.assertRaises(ValueError):
            port(x[0].tolist())

    def test_invalid_candidate(self):
        p = FIXED[0].copy()
        p[1] = SHORT
        with self.assertRaises(ValueError):
            evaluate(self.data,self.y,p[None,:])
