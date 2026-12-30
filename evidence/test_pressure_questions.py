import unittest
from itertools import product
from lab.pressure_questions import exhaustive_word,shortest,variants,planned
from lab.pressure_lag import fixture,reference,setup,separate
from lab.chamber import say

class TestQuestions(unittest.TestCase):
    def test_coverage(self):
        w=exhaustive_word()
        self.assertEqual(len(w),29)
        self.assertEqual(set(zip(w,w[1:],w[2:])),set(product(range(3),repeat=3)))

    def test_holes(self):
        a=(((3,6),),0,(((0,1,0),(1,1,2),(2,1,2)),(0,1,0)))
        X=[[3,3,0]]
        competitors=list(variants(a,X))
        self.assertGreater(len(competitors),0)
        seen=False
        for m in competitors:
            self.assertEqual(say(a,X).tolist(),say(m,X).tolist())
            p=shortest(a[2],m[2])
            if p:
                x=[(2,3,0)[i] for i in p]
                self.assertNotEqual(say(a,[x]).tolist(),say(m,[x]).tolist())
                seen=True
        self.assertTrue(seen)

    def test_untaught(self):
        b,fn,G,j=fixture(210,'lag')
        for w in product((0,65535,G[j][1]&-G[j][1]),repeat=6):
            s=(0,)*len(G)
            y=[]
            for v in w:
                s,r=reference(G,j,'lag',s,v)
                y.append(r)
            self.assertEqual(fn(w),y)

    def test_changed_purchase(self):
        b,fn,G,j=fixture(211,'retry')
        a,x,y,e,_=planned(211,b,fn,setup(211))
        u,r,z,f,_=planned(211,b,fn,setup(211),mutate=False)
        i=next(i for i in range(16) if x[i]!=r[i])
        self.assertGreaterEqual(i,11)
        self.assertEqual(y[:i],z[:i])
        self.assertGreater(e[i-8][2],0)
        self.assertIsNone(separate(G,j,'retry',a,list(range(5)),b))
        self.assertIsNotNone(separate(G,j,'retry',u,list(range(5)),b))
