"""Independent fixtures for the measured contact challenge."""
from collections import Counter
from itertools import product
from unittest import TestCase
import math

import numpy as np
if __package__:
    from . import rival as r
    from .rival_examples import run,generate,markers,linear
else:
    import rival as r
    from rival_examples import run,generate,markers,linear


def array():
    return [r.DEFAULT.copy() for _ in range(12)]


def contacts(rows):
    return [run(rows,w) for w in r._pairs()]


class RivalTests(TestCase):
    def test_all_profiles_with_gauge(self):
        rows=array()
        count=0
        for b in product(range(3),repeat=3):
            if 0 not in b:
                continue
            for t in product(range(3,6),repeat=3):
                for keys in product((1,2),repeat=2):
                    rows[1]=list(b+t+keys)
                    a=run(rows,r.gauge(1))
                    peaks,deficits,bottoms=r.endpoints([None,None,a])
                    self.assertEqual(peaks[1],max(t))
                    self.assertEqual(bottoms[1][::2],b[::2])
                    self.assertEqual(tuple(max(t)-z for z in deficits[1][::2]),t[::2])
                    count+=1
        self.assertEqual(count,2052)

    def test_joint_alias(self):
        # Either edit alone is hidden on every path. Their combination
        # lowers the second height of an overlap of width two.
        empty=array()
        top=array()
        top[1][4]=3
        base=array()
        base[2][1]=1
        both=array()
        both[1][4]=3
        both[2][1]=1
        self.assertEqual(contacts(empty),contacts(top))
        self.assertEqual(contacts(empty),contacts(base))
        self.assertEqual(run(empty,[10,22]),[4,8])
        self.assertEqual(run(both,[10,22]),[4,7])

    def test_two_coordinates(self):
        x=r.OPEN+[r.gauge(i)[:5]+[0]for i in range(1,12)]+markers()+[r.OPEN[0]]*12
        def panel(mode,alpha,beta):
            tab=array()
            for i in range(1,12):
                key=[1+(i&1),1+(i%3==0)] if mode else [0,0]
                tab[i]=[2,0,2,3,4,3]+key
            tab[1][3:5]=[4,alpha]
            tab[2][:3]=[0,beta,1]
            return tab
        lib=r._native()
        for mode in (False,True):
            bank=[panel(mode,u,v)for u in (3,4) for v in range(3)]
            for table in bank:
                y=[run(table,w,-2)for w in x]
                survivors=[item for item in bank if [run(item,w,-2)for w in x]==y]
                rows,bill=r._assemble(lib,x,y,768)
                self.assertEqual(bill['unions'],21)
                self.assertEqual(bill['keyed'],len(survivors))
                self.assertEqual(bill['neutral'],0 if mode else len(survivors))
                self.assertEqual(sorted(a[:,:6].tolist()for a in rows),
                                 sorted([b[:6]for b in tab]for tab in survivors))

    def test_forecasts_and_scores(self):
        tables=[generate(i,3)[0] for i in range(4,10)]
        models=np.asarray(tables,np.int8)
        engine=r._native()
        pick,cost=r._inform(engine,models)
        expected=[run(tab,pick)for tab in tables]
        self.assertEqual(r._run(engine,models,[pick])[:,0].tolist(),expected)
        # In this fixture first-tick maxima vary, whereas all gauge
        # hypotheses share each maximum. The beam groups answers 2..6.
        for j in range(5):
            bins=Counter(tuple(v[1:j+2])for v in expected)
            prob=[a/len(expected) for a in bins.values()]
            self.assertAlmostEqual(cost['bits'][j],-sum(z*math.log2(z)for z in prob))
            self.assertEqual(cost['responses'][j],len(bins))
        words=np.random.default_rng(282).integers(120,size=(7,16),dtype=np.uint8)
        scores=np.zeros(len(tables)+1,np.uint64)
        engine.utility(len(tables),7,16,models.ctypes.data,words.ctypes.data,scores.ctypes.data)
        test=[0]*(len(tables)+1)
        for word in words.tolist():
            for vals in zip(*(run(rules,word) for rules in tables)):
                bins=Counter(vals)
                for i,v in enumerate(vals):
                    test[i]+=bins[v]
                test[-1]+=max(bins.values())
        self.assertEqual(test,scores.tolist())

    def test_preserves_tapes(self):
        table,off=generate(13812,3)
        calls=[]
        def ask(word):
            calls.append(word)
            return run(table,word,off)
        t=r.buyer(ask)
        self.assertEqual(t['x'],calls)
        self.assertEqual(t,r.buyer(lambda w:run(table,w,off)))
        for cap in (16,32):
            p=t['x'][:cap],t['y'][:cap]
            spec,w=r.solve(*p)
            self.assertEqual((spec,w),r.solve(*p))
            self.assertEqual([run(linear(spec),a,off)for a in p[0]],p[1])
            if cap==32:
                self.assertTrue(w['certified'])
                self.assertEqual(contacts(linear(spec)),contacts(table))
        x=r.OPEN*8
        self.assertIsNone(r.solve(x,[run(table,a,off)for a in x])[0])
