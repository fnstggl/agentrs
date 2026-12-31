"""Synthetic checks for the prefill purchase and deployment reader."""
from itertools import product
from math import log
import unittest

import numpy as np

if __package__:
    from . import buy_check as b, screen_check as s, fields as f
else:
    import buy_check as b
    import screen_check as s
    import fields as f


class ScreenCheck(unittest.TestCase):
    def test_controls(self):
        words = b.fixed()
        self.assertEqual(len(words),32)
        for shift,reverse in product(range(7),(False,True)):
            model = ['flat',shift,[],[]]
            y = f.final(f.simulate(model,words),reverse)
            self.assertEqual(b.commission(y),(reverse,model))
            actual,decisions = b.cluster(y)
            if shift:
                self.assertEqual(actual,words)
                self.assertTrue(all(r['stage']=='shift' for r in decisions[2:]))
            else:
                self.assertEqual([d['stage'] for d in decisions[20:]],['mean-or-empty']+['empty']*11)
        altered = b.fixed()
        altered[3] = altered[4]
        y = f.final(f.simulate(f.INSTALLED,altered))
        tape = dict(x=altered,y=y,events=f.tape(altered,y)['keys'],decisions=[],
                    bill=dict(tokens=183,ratings=153,buttons=121,defaults=30,
                              breaks=30,resets=32,replies=32))
        with self.assertRaises(ValueError):
            b.verify('fixed',tape,f.INSTALLED,False)

    def test_occupancy(self):
        # Five represented labels. Slots 5 and 6 must both appear at least once.
        options = {0:{1,2}, 7:{1}, 8:{1,2}, 9:{}, 17:{1,4}}
        allowed = [set(v) if j<3 else set(v)|{5,6} for j,v in options.items()]
        actual = b.multiplicities(range(5),options,[0,7,8])
        counts = [0]*8
        for tpl in product(*allowed):
            if {5,6}.issubset(tpl):
                counts[sum((t==1)<<j for j,t in enumerate(tpl[:3]))] += 1
        self.assertEqual(actual,counts)

    def test_entropy(self):
        # The first two columns carry the same information and are identical words.
        z = np.array([[0,0,0],[0,0,1],[1,1,0],[1,1,1]])
        ix,steps = b.entropy(z,[.25]*4,[[0],[0],[1]],2)
        self.assertEqual(ix,[0,2])
        self.assertAlmostEqual(steps[-1]['entropy'],log(4))
        self.assertAlmostEqual(steps[0]['entropy'],log(2))

    def test_prediction(self):
        models = [row[0] for row in f.source(45021).values()]
        probes = b.menu(8)+[b.probe(i,[i,i],[6,0]) for i in range(21)]
        flags = [True,False,True,True,False]
        z = b.forecast(models, flags, probes)
        self.assertEqual(z.tolist(), [f.final(f.simulate(m,probes),r) for m,r in zip(models,flags)])

    def test_short_witness(self):
        model = ['last',0,[j%7 for j in range(21)],[j%7 for j in range(21)]]
        total = ['total',0,*model[2:]]
        for other,length in ((f.INSTALLED,4),(total,5)):
            witness = s.difference(dict(fallback=False,survivors=[model,other],flags=[True,True]))
            self.assertEqual(len(witness['inquiry']),length)
            self.assertEqual(len(witness['padded']),8)
            self.assertEqual(len(set(witness['answers'])),2)

    def test_sign_refit(self):
        answers = [1]*32+[5]*128
        y = [1]*10+[5]*22
        a = s.assess({'sha':'x'},answers,[1]*128,y,16)
        h = s.assess({'sha':'x'},answers,[1]*128,y,32)
        self.assertFalse(a['flag'])
        self.assertTrue(h['flag'])
        self.assertEqual([a['hits'],h['hits']],[0,128])


if __name__=='__main__':
    unittest.main()
