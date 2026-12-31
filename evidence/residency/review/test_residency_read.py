import unittest
import itertools
import numpy as np
if __package__:
    from . import residency_math as m, residency_bounds as bounds
else:
    import residency_math as m
    import residency_bounds as bounds


def explicit(mode,w,row,cap):
    waiting=[]
    result=[]
    for i in row:
        hit=i in waiting
        result.append(int(hit))
        if hit and mode==2:
            continue
        if hit:
            waiting.remove(i)
        waiting.append(i)
        while sum(w[j] for j in waiting)>cap:
            waiting.pop(0)
    return result


class Checks(unittest.TestCase):
    def test_recency(self):
        words=list(itertools.product(range(4),repeat=5))
        for mode in (2,3):
            for w in ([4]*20,[8]*20,[4,8,5,6]*5):
                actual=m.traces([mode,w],words)
                for i,cap in enumerate((16,17,18)):
                    expected=[explicit(mode,w,row,cap) for row in words]
                    np.testing.assert_array_equal(actual[i],expected)

    def test_whole_session(self):
        rng=np.random.default_rng(32162)
        words=m.sessions(32163,(19,16)).tolist()
        population=rng.integers(4,9,size=(100,20)).tolist()
        signed=[]
        for mode in (2,3):
            for test in (population[0],population[1]):
                y=m.paid([mode,test],words,0,rng.integers(16,19,len(words)))
                signed.append(y)
        for target in signed:
            for mode in (2,3):
                lo,hi=m.intervals(mode,population,words,target.tolist())
                equations=bounds.inequalities(mode,words,target.tolist())
                if equations is None:
                    self.assertFalse(np.all(lo<=hi,axis=1).any())
                else:
                    c,d=equations
                    ok=(np.asarray(population)@c.T<=d).all(1)
                    np.testing.assert_array_equal(ok,(lo<=hi).all(1))
                for i,w in enumerate(population):
                    by=(m.traces([mode,w],words)==target).all(2)
                    levels=np.arange(16,19)[:,None]
                    np.testing.assert_array_equal(by,(levels>=lo[i])&(levels<=hi[i]))

    def test_capped(self):
        for mode in (2,3):
            words=[[0,1,2,0]]
            answers=[[0,0,0,1]]
            done,part,_=bounds.feasible(mode,words,answers,leaf_cap=8)
            self.assertFalse(done)
            self.assertEqual(len(part),8)
            self.assertTrue(all(sum(w[:3])<=18 for w in part))
            done,part,_=bounds.feasible(mode,words,[[0,1,0,1]])
            self.assertTrue(done)
            self.assertEqual(part,[])

    def test_inequality(self):
        word=[0,1,2,0,3,4,5,3]
        w=[5,6,6,6,6,6]+[4]*14
        # The first triple needs >=17 to hit and the second needs >=18.
        expected=[0,0,0,0,0,0,0,1]
        for mode in (2,3):
            raw=m.traces([mode,w],[word])[:,0]
            self.assertTrue((raw==expected).any(0).all())
            lo,hi=m.intervals(mode,[w],[word],[expected])
            self.assertFalse((lo<=hi).any())

    def test_size_witness(self):
        w=[4]*20
        same=[5]+w[1:]
        self.assertIsNotNone(m.separate(w,same))
        self.assertIsNone(m.separate([8]*20,[7]*20))
        a=[0,1,0,2,0,3,0,4,0]
        for cap in range(16,19):
            self.assertNotEqual(explicit(2,w,a,cap),explicit(3,w,a,cap))

    def test_controls(self):
        for mode in range(2):
            pred=m.forecast([mode,[]],m.OPEN)
            self.assertEqual(pred[0,:mode+1].tolist(),[0]*(mode+1))
            self.assertTrue(np.all(pred[0,mode+1:]==3))
            self.assertEqual(int(pred[1,2]),3*mode)


if __name__=='__main__':
    unittest.main()
