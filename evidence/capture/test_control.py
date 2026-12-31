import unittest
import json
import numpy as np
from lab.capture import trace
from lab.rollup import orientation
from rollup.trial import draw
from work.route import canonical
from random import Random
from .control import acquire,rank,deploy,streams,freeze
from .fixed import tree,values,fit


def raw(x,y):
    sign,loss = orientation(np.asarray(x)[:,:,0],y)
    return 0,dict(survivors=[0],costs=[min(loss)],signs=[sign],weights=[1.])


class Controls(unittest.TestCase):
    def test_bank(self):
        rng = Random(33997)
        x = np.array([draw(rng) for _ in range(5)])
        predictions = values(x)
        self.assertEqual(len(predictions),2598)
        for i,p in enumerate(predictions):
            np.testing.assert_array_equal(trace(tree(i),x),p)
        for i in (0,4,101,2204):
            t,r = fit(x,-predictions[i])
            self.assertEqual(min(r['errors'][-1]),0)
            self.assertEqual(t['fixed'],tree(r['indices'][-1]))

    def test_early(self):
        def run(design,late):
            idx = 0
            def ask(lot):
                nonlocal idx
                idx += 1
                return [row[0]*(-1 if late and idx>16 else 1) for row in lot]
            tape,_ = acquire(ask,design,*streams(53001,design),raw)
            return json.loads(canonical(tape))
        a,b = run('active',False),run('active',True)
        self.assertEqual(a['locks']['16'],b['locks']['16'])
        self.assertNotEqual(a['locks']['32'],b['locks']['32'])
        self.assertEqual(a['events']['8']['selected'],list(range(4)))
        d,e = run('dense',False),run('axis',False)
        self.assertEqual(d['x'][14:],e['x'][14:])
        for j in range(2,14):
            self.assertEqual(d['x'][j][1:],e['x'][j][1:])
            self.assertEqual(e['x'][j][0],[(1-2*(j%2))*int(i==j//2-1) for i in range(6)])

    def test_entropy(self):
        data = [[[0]*6 for _ in range(8)] for _ in range(32)]
        data[8][5][1] = 1
        bank = dict(survivors=[0,1,2],signs=[1,1,1],costs=[1,1,2])
        lots,ev = rank(16,data,bank)
        self.assertTrue(ev['fallback'])
        self.assertAlmostEqual(ev['ordered'][0]['entropy'],np.log(2))
        self.assertEqual(lots[0],data[8])
        bank['weights'] = [0,0,1]
        lots,ev = rank(16,data,bank)
        self.assertFalse(ev['fallback'])
        self.assertEqual(ev['selected'],list(range(8)))

    def test_sign(self):
        x = [[[-1]*6]*8]*32
        y = [[-1]*8]*16+[[1]*8]*16
        g = freeze(1)
        r = deploy(g,x,y,x,np.array(y))
        self.assertEqual(r['sign'],1)
        self.assertEqual(r['complete'],16)
        g['tree'] = 2
        with self.assertRaises(ValueError):
            deploy(g,x,y,x,np.array(y))
