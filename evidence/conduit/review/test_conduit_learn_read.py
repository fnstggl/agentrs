"""Adversarial tests of signed inputs, reset behavior and counterfactuals."""
from collections import Counter
from copy import deepcopy
import unittest
import numpy as np
if __package__:
    from . import conduit_learn_read as q
else:
    import conduit_learn_read as q

tr,c=q.tr,q.c


def program(spec):
    raw=tr.canonical(spec)
    return dict(raw=raw,sha=c.sha(raw.encode()),spec=spec)


class Signed(unittest.TestCase):
    def test_first_history(self):
        pair=[5,[0,0,[0]*60,[[0,30,2]],'intact']]
        x=[[0,0,1,1],[1,1,0,1]]
        values,_=tr.evaluate(pair,x)
        self.assertEqual(values.tolist(),[[1,1,0,1],[0,1,0,0]])
        reset=deepcopy(pair)
        reset[1][0]=1
        signals,_=tr.evaluate(reset,x)
        self.assertEqual(signals.tolist(),[[0,1,0,1],[0,1,0,0]])
        vm=q.pilot.validate(program(reset))
        tr.measured(vm,x,reset,Counter())
        with self.assertRaisesRegex(ValueError,'feature'):
            tr.measured(vm,x,pair,Counter())

    def test_matched_graph(self):
        pairs=[[0,17,4],[2,50,-2],[1,29,1]]
        x=[5,[1,-1,[i%5-2 for i in range(60)],pairs,'intact']]
        args=[program([5,x[1][:-1]+[name]]) for name in ('intact','cut','sham')]
        machines=[q.pilot.validate(a) for a in args]
        self.assertEqual(len(set(len(vm.ops) for vm in machines)),1)
        stats=tr.attest(args[0],args[1],Counter())
        self.assertEqual(stats['products'],3)
        full=tr.crossed(pairs)
        a=machines[0].run(q.pilot.encode(full[:1])[0].tolist())
        b=machines[2].run(q.pilot.encode(full[:1])[0].tolist())
        self.assertEqual(a,b)
        self.assertNotEqual(args[0]['raw'],args[2]['raw'])

    def test_threshold_alias(self):
        # With no explicit pair left, a threshold can still implement AND.
        w=[1,1]+[0]*58
        pairs=[[0,1,3]]
        spec=[5,[0,-1,w,pairs,'cut']]
        binary,v=tr.evaluate(spec,tr.crossed(pairs))
        self.assertTrue((tr.contrast(binary[:,1])==1).all())
        self.assertTrue((tr.contrast(v[:,1])==0).all())

    def test_duplicates(self):
        with self.assertRaisesRegex(ValueError,'duplicate'):
            tr.terms([5,[1,0,[0]*60,[[1,9,2],[9,1,3]],'intact']])

    def test_future_exclusion(self):
        x=c.OPEN+[[1,127,0,1,0,5,12,11]]
        y=[[0]*8,[1,0,0,0,0,0,0,0],[1]*8]
        a=q.fc.event(x[:2],y[:2],x[2],None)
        y[2]=[0]*8
        b=q.fc.event(x[:2],y[:2],x[2],None)
        self.assertEqual(a,b)
        self.assertEqual(a['forecast'][2],.01)
        self.assertNotIn('reply',a)
