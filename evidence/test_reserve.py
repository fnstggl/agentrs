"""Exact mechanical checks. No development grade."""
import json
import unittest
from itertools import product
from lab.agent import witness,prepare
from lab.cost import Meter
from lab.export import compile_table,materialize
from lab.graph import Program
from lab.refit import geometry,refit
from lab.reserve import freeze
from word_exact import _compare


class Reserve(unittest.TestCase):
    def test_generated_pairs(self):
        for a in range(4):
            m=Meter()
            base,past,offers,_,_,_=witness(a,0)
            self.assertEqual(witness(a,1)[1],past)
            options,_,_,_=prepare(base,past,offers,m)
            self.assertEqual(len(options),2)
            frozen=freeze(options,m,3)
            self.assertEqual(len(json.loads(frozen)),3)
            self.assertEqual(frozen,freeze(options[::-1]+options,m,3))
            before=m.bill().rejected
            self.assertIsNone(freeze(options,m,2))
            self.assertEqual(m.bill().rejected,before+1)
            # Only now reveal a separating response. Neither old graph
            # alone can express both continuations by fitting labels.
            for side in (0,1):
                _,_,_,_,run,target=witness(a,side)
                w=(a,a)
                fit=past+[(w,run(w))]
                def exact(g):
                    model=refit(g,fit,m)
                    self.assertEqual(geometry(model),g)
                    p=Program.load(compile_table(**model).dump())
                    return _compare(target,materialize(p,len(model['graph'])))['exact']
                self.assertTrue(exact(frozen))
                self.assertEqual(sum(exact(geometry(c)) for c in options),1)
                for replacement in (0,1):
                    cut=json.loads(frozen)
                    self.assertEqual(cut[1][a],2)
                    cut[1][a]=replacement
                    self.assertEqual(exact(geometry(dict(graph=cut))),replacement==side)
                self.assertTrue(exact(frozen))

    def test_future_differences(self):
        # States 0 and 1 have identical immediate labels. They cannot
        # be merged, as the suffix (0,) distinguishes them.
        t=[[1]*4,[2]*4,[2]*4,[3]*4]
        c=dict(graph=t,labels=[0,0,1,3])
        self.assertEqual(json.loads(freeze([c],Meter(),3)),t[:3])
        c['labels']=[1,1,1,2]
        self.assertEqual(json.loads(freeze([c],Meter(),1)),[[0]*4])

    def test_missing_candidate(self):
        base,past,offers,_,run,target=witness(2,0)
        m=Meter()
        opts,_,_,_=prepare(base,past,offers,m)
        wrong=[c for c in opts if not _compare(target,c)['exact']]
        g=freeze(wrong,m)
        fit=[(w,run(w)) for w in product(range(4),repeat=3)]
        self.assertFalse(_compare(target,refit(g,fit,m))['exact'])

    def test_live(self):
        from lab.agent import train
        from lab.reserve_live import step
        m=Meter()
        est=train(m)
        snapshots=[]
        for side in (0,1):
            base,past,offers,_,run,target=witness(3,side)
            for cut in (False,True):
                trace=[]
                def buy(w):
                    self.assertEqual(len(trace),1)
                    self.assertEqual(trace[0]['selected'],w)
                    self.assertIn('frozen',trace[0])
                    return run(w)
                raw=step(base,past,offers,est,buy,m,trace.append,3,cut)
                machine=materialize(Program.load(raw),3)
                self.assertEqual(geometry(machine),trace[0]['frozen'])
                if not cut:
                    snapshots.append(trace[0])
                    self.assertEqual(trace[0]['selected'],(3,3))
                    self.assertTrue(_compare(target,machine)['exact'])
                else:
                    self.assertNotEqual(trace[0]['selected'],(3,3))
                    self.assertEqual(_compare(target,machine)['exact'],side==0)
            self.assertIsNone(step(base,past,offers,est,lambda _:self.fail(),m,
                                   trace.append,2))
        self.assertEqual(*snapshots)
