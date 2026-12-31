"""Small direct enumeration, separating words, support, and score mutations."""
import itertools
import os
import unittest
import numpy as np
if __package__:
    from . import read_math as m,read_bound as b,read_deploy as d,read_support as s
else:
    import read_math as m,read_bound as b,read_deploy as d,read_support as s


class Replay(unittest.TestCase):
    def test_word(self):
        spec=[[0]*8,[m.PAIRS.index((2,3))]*8]
        other=[[1]*8,spec[1]]
        word=m.separator(spec,other)
        self.assertEqual(m.simulate(spec,[word])[0,7:9].tolist(),[8,8])
        self.assertEqual(m.simulate(other,[word])[0,7:9].tolist(),[8,7])
        self.assertEqual(m.simulate(other,[[2,4]])[0,1],1)
        self.assertEqual(m.simulate(other,[[4]])[0,0],0)
        q=[list(range(8)),[1,0,2,3,4,5,6,7]]
        for mode in (0,1):
            left,right=([[mode]*8,p] for p in q)
            w=m.separator(left,right)
            self.assertEqual(len(w),12)
            self.assertGreater(m.simulate(left,[w])[0,7],m.simulate(right,[w])[0,7])

    def test_mixed(self):
        x=[4,4,2,1,0,6,1,2,2,8,1,3]
        p=[3,9,1,27,31,15,2,4]
        for row in itertools.product([0,1],repeat=8):
            state=[0]*9
            expected=[]
            for token in x:
                z=[0]
                for i,charge in enumerate(row):
                    z.append(max(z[-1],state[i+1]-charge,state[i]+int(token in m.PAIRS[p[i]])))
                state=z
                expected.append(z[-1])
            self.assertEqual(m.simulate([list(row),p],[x])[0].tolist(),expected)

    def test_error(self):
        for dist in ([1],[1,1],[2,1,0],[0,0,0],[2,3]):
            def pmf(k):
                return .5 if k==0 else .25 if abs(k)==1 else 0.
            exact=0.
            for word in itertools.product((-1,0,1),repeat=len(dist)):
                q=np.prod([pmf(k) for k in word])
                r=np.prod([pmf(k-d0) for k,d0 in zip(word,dist)])
                exact+=min(q,r)*.5
            self.assertEqual(exact,b.error_probability(dist))

    def test_complete(self):
        # Constants with opposite errors on two saturated ticks force the
        # exact counts 8,7,1,0,... . Only the atypical pair's location varies.
        x=np.repeat(np.arange(10)[:,None],12,1)
        p=[m.PAIRS.index((0,1))]*7+[m.PAIRS.index((0,2))]
        solver=s.Solver(os.environ['ALIGN_CHECK_LIBRARY'])
        for h in (1,-1):
            y=h*m.simulate([[0]*8,p],x)
            y[:,10]+=1
            y[:,11]-=1
            actual=solver.collect(x,y)
            expected={(law,h,*q) for law in (0,1) for q in set(itertools.permutations(p))}
            self.assertEqual(set(map(tuple,actual)),expected)
            _,loss,w=s.score(actual,x,y)
            self.assertTrue(np.all(loss==20))
            self.assertEqual(len(set(w)),1)
            with self.assertRaises(ValueError):
                s.score(actual,x,np.zeros_like(y))
            self.assertIsNone(solver.collect(x,y,cap=0))

    def test_sentinel(self):
        f=np.array([[0,0,1,1],[2,2,3,3]])
        g=np.array([[3,1,2,2],[0,0,2,2]])
        q=d.summary(f,1,g)
        self.assertEqual((q['hits'],q['floor'],q['mask']),(0,1,'00'))
        self.assertEqual(d.summary(g,1,g)['hits'],8)
        self.assertEqual(d.signed_error(np.zeros((1,1,4)),np.array([[0,1,-1,0]])).tolist(),[[2,0,0]])

    def test_reject(self):
        with self.assertRaises(ValueError):
            m.simulate([[1]*8,[45]*8],[[0]])
        with self.assertRaises(ValueError):
            m.simulate([1,[]],[[10]])
        with self.assertRaises(ValueError):
            d.o.verify(dict(x=m.OPEN,y=m.OPEN))
        with self.assertRaises(ValueError):
            m.total(dict(cpu=-1.,wall=2.,kib=16))
        self.assertFalse(m.eligible(dict(cpu=5.,wall=1.,kib=524289)))


if __name__=='__main__':
    unittest.main()
