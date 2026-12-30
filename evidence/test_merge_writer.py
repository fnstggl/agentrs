import unittest
import numpy as np
from lab.merge_live import *
from lab.alias_graph import alias_space
from timing.host import task,ALL
from timing.run import exact,convert,split
from timing.fork import fork

class TestMergeWriter(unittest.TestCase):
    def test_basis(self):
        self.assertTrue(np.array_equal(ALL,inputs(np.arange(4096))))
        for k in range(4):
            g=(k,(0,1,2),(3,2,4))
            v=Program.load(emit(g)).run(list(range(4096)))
            np.testing.assert_array_equal(v,predict([g],ALL)[0])
            self.assertNotEqual(emit(g),emit(g,True))
    def test_exact(self):
        for k in ('mixed','double','keep'):
            pre,y=task(8900,k)
            _,tail,_=split(8900,pre)
            rows=pre+[(j,int(y[j])) for j in tail]
            best=exact(rows)[-1]
            self.assertEqual(best[1],1144386)
            self.assertEqual(best[-1],0)
            idx,w=np.asarray(rows).T
            self.assertEqual(fit(predict([convert(best[0])],ALL[idx]),w)[2][0],0)
    def test_fork(self):
        net=train(9,4)[0]
        p=practice(91)
        pre,y=task(8900,'join')
        offers,tail,ask=split(8900,pre)
        def record(y):
            events=[]
            def meter(f):
                self.assertIn(f['row'],offers[len(events)])
                events.append(f)
                return int(y[f['row']])
            return fork(pre,offers,net,p,'live',meter),events
        a=record(y)
        damaged=y.copy()
        damaged[ask]+=100
        damaged[tail]+=100
        self.assertEqual(a,record(damaged))
        self.assertEqual(len(a[1]),8)
    def test_reopen(self):
        first,_=task(8900,'keep')
        g=(0,(1,0,4),(2,1,2))
        options=alias_space([g],first,Counter())
        self.assertTrue(any(size(e)>size(g) for e in options))
