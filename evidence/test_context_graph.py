from collections import Counter
from unittest import TestCase
from lab.context_graph import basis, advance, cold, infer, run
from lab.stream_session import predict,fit

class TestContext(TestCase):
    def setUp(self):
        self.base={'graph':[[1,2,0,0],[2,0,0,1],[0,1,1,2]],'labels':[2,0,3]}
        m=self.base['graph'],self.base['labels']
        self.initial=[(w,predict(m,w)) for w in [(1,0,0,2,2,2),(0,1,0,0,1,2)]*4]

    def test_trigger(self):
        labs,known,missing,ops=basis(self.initial,True)
        self.assertEqual(missing,(3,))
        self.assertEqual(len(ops),27)
        self.assertAlmostEqual(sum(ops.values()),1)
        self.assertEqual(advance((3,),3,(3,),1,True),(3,))
        self.assertEqual(advance((3,),3,(3,),1,False),())

    def test_contradiction(self):
        d=self.initial+[([3,1],[2,2,2])]
        m=infer(basis(self.initial,True),d,Counter())
        self.assertTrue(m)
        self.assertGreater(m[0].h,0)
        self.assertFalse(infer(basis(self.initial,True),d+[([3,1],[2,2,0])],Counter()))

    def test_export(self):
        m=self.base['graph'],self.base['labels']
        g,d,_,bill,rank=run(self.base,self.initial,lambda w:predict(m,w),234)
        self.assertEqual(g,cold(self.base,d)[0])
        self.assertEqual(len(d),16)
        for w,z in d:
            self.assertEqual(predict((g,fit(g,d)),w),z)
