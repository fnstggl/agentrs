from unittest import TestCase
from .mixed import *
from .buyer import initial,policy,fit
from .world import sample
from lab.merge_transducer import predict

class Mixed(TestCase):
    def setUp(self):
        self.weights=[3,7,5,9]
        def answers(w):
            n=sum(self.weights[a]<<i for i,a in enumerate(w))
            b=[(n>>i)%2 for i in range(len(w))]
            return tuple(x^int(i>=2 and b[i-1] and b[i-2]) for i,x in enumerate(b))
        self.answers=answers
        self.d=[(w,answers(w)) for w in sample(32)]
    def test_all_transforms(self):
        for r in range(16):
            for y in product(range(2),repeat=6):
                g=[[(0,0),(1,0)]]
                self.assertEqual(undo(predict(wrap(g,r),y),r),y)
    def test_rebuild(self):
        s=Solver().advance(self.d[:8])
        s.advance(self.d)
        h,t=s.select(None)
        self.assertIsNotNone(t)
        k,u=solve_equations(self.d)
        self.assertEqual(u['weights'],self.weights)
        self.assertEqual(h,Solver().advance(self.d[::-1]).select(None)[0])
        for w in sample(78,64,16):
            self.assertEqual(tuple(predict(h,w)),self.answers(w))
            self.assertEqual(tuple(predict(k,w)),self.answers(w))
    def test_missing_symbol(self):
        s=Solver().advance([row for row in self.d if row[0][0]!=3])
        self.assertFalse(s.valid)
        self.assertTrue(s.partial)
    def test_snapshot(self):
        s=Solver().advance(self.d[:8])
        with self.assertRaises(ValueError):s.advance(self.d[::-1])
    def test_reject_stale(self):
        s=Solver().advance(self.d)
        self.assertTrue(s.valid)
        w=(0,)*12; y=self.answers(w)
        with self.assertRaises(ValueError):s.advance(self.d+[(w,(0,)*12)])
        s.advance(self.d+[(w,y[:-1]+(1-y[-1],))])
        self.assertFalse(s.valid)
    def test_rank_deficient(self):
        d=[row for row in self.d if row[0][0]!=3]
        g,info=strong(d)
        self.assertTrue(info['work']['deficient'])
        self.assertEqual(info['weights'],self.weights)
    def test_even(self):
        eq=[([2,0,0,0],14),([1,2,0,0],9),([0,0,8,0],16),([0,0,0,1],2)]
        self.assertEqual(list(reduced(eq)),[[7,1,2,2]])
        self.assertEqual(list(reduced(eq+[([2,2,0,0],3)])),[])
