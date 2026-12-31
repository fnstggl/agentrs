"""Direct controls for counts, terminal predictions and the planning boundaries."""
import unittest
import numpy as np
if __package__:
    from . import forecast_check as f
else:
    import forecast_check as f


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=f.Context()
        cls.x=[[],[0,1],[3,4],[0,3,9],[1,2,25],[0,2,41],[6,7],
               [9,14,17],[4,3],[1,3,57],[1,3,73],[0,2,9,9],[4,5],
               [3,7,31,42],[0,2,12,14,28],[0,1]]
        cls.y=[1,0,1,0,0,0,1,1,0,1,0,1,0,1,0,0]
        cls.profiles=dict(late=[.01,.02,.03,.04,.40,.43,.07],
                          late_shuffled=[.1,.1,.06,.02,.2,.3,.22],uniform=[1/7]*7)
        cls.plans=cls.c.forecast(cls.x,cls.y,cls.profiles)

    def test_fresh_heads(self):
        for n in (16,32):
            table=f.probabilities(n)
            for i in range(n+1):
                for k in range(n+1):
                    for j in range(max(0,i+k-n),min(i,k)+1):
                        clean=[1]*k+[0]*(n-k)
                        reply=[1]*j+[0]*(k-j)+[1]*(i-j)+[0]*(n-k-i+j)
                        self.assertTrue(np.allclose(f.fit_head(clean,reply),
                            table[(n+1)**2*i+(n+1)*k+j],rtol=0,atol=1.e-12))

    def test_held_losses(self):
        Z=f.s.matrix(self.x)
        for name,p in self.plans.items():
            models,sensors,tests,answers=p.draw
            basis=Z if name=='repeated' else self.c.basis
            for j in (p.index,1122,2146):
                bits=self.c.goals[:,j].astype(int)
                old=Z[:,j].astype(int).tolist()
                before=f.fit_head(old,self.y)[bits]
                delta=[]
                for index,ok,model,sensor in zip(tests,answers,models,sensors):
                    extension=basis[index,j].astype(int).tolist()
                    after=f.fit_head(old+extension,self.y+ok.astype(int).tolist())[bits]
                    target=f.LEVELS[sensor,self.c.goals[:,model].astype(int)]
                    delta.append(float(np.mean((after-target)**2-(before-target)**2)))
                self.assertAlmostEqual(float(p.change[j]),float(np.mean(delta)),places=11)
                self.assertAlmostEqual(float(p.sd[j]),float(np.std(delta)),places=11)

    def test_prefix_and_proposals(self):
        with self.assertRaises(ValueError):
            self.c.forecast(self.x+[[]],self.y+[1],self.profiles)
        for pos in range(4):
            np.testing.assert_array_equal(self.plans['plan'].draw[pos],
                                          self.plans['future'].draw[pos])
        self.assertFalse(np.array_equal(self.plans['plan'].draw[2],
                                        self.plans['repeated'].draw[2]))
        self.assertEqual(len(self.plans['known'].ids),2147)
        for row in self.plans['plan'].draw[2]:
            self.assertEqual(len(set(row)),16)

    def test_tamper(self):
        good=dict(score=.01,draws=256,index=234,scenarios='A',winning_head=[.2,.8])
        for k,replacement in [('score',.02),('draws',255),('index',235),
                              ('scenarios','B'),('winning_head',[.8,.2])]:
            with self.assertRaises(ValueError):f.check_record(good,dict(good,**{k:replacement}))


if __name__=='__main__':
    unittest.main()
