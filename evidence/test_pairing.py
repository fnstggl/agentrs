import unittest
import numpy as np
from lab.pairing import Belief,Space,fit
from lab.worlds.pairing import problem
from lab.pairing_run import restart

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (a,b,cls.sale,cls.test,cls.other),cls.truth,_=problem(22,0)
        cls.space=Space(a,b)

    def test_cells(self):
        for k in range(len(self.space.cells)):
            self.assertEqual(self.space.graph(k).run(list(range(256))),self.space.cells[k].tolist())

    def test_snapshots(self):
        root=Belief(self.space)
        for j in self.sale[:8]:
            root.observe(j,self.truth[j])
        before=root.digest()
        live=root.fork()
        self.assertEqual(before,live.digest())
        live.prob[0,3]=.13
        self.assertNotEqual(before,live.digest())
        self.assertEqual(root.digest(),before)
        for i in (8,16,24,32):
            if i>8:
                for j in self.sale[i-8:i]:
                    root.observe(j,self.truth[j])
            x=self.sale[:i]
            k,m,w,p=restart(self.space,x,self.truth[x],self.test)
            j,h,a,b=self.space.select(*root.current(),self.test)
            self.assertEqual((k,m),(j,h))
            np.testing.assert_allclose(w,a,atol=1e-12)
            np.testing.assert_allclose(p,b,atol=1e-12)

    def test_value(self):
        root=Belief(self.space)
        for j in self.sale[:8]:
            root.observe(j,self.truth[j])
        def mean(model,ids):
            w,p=model.current()
            return w@p[np.arange(len(p))[:,None],self.space.cells[:,ids]]
        for j in self.sale[8:14]:
            scores=self.space.score(*root.current(),[j],self.test)
            p=.01+.98*mean(root,[j])[0]
            reduction=0.
            for y,pr in enumerate((1-p,p)):
                f=root.fork()
                f.observe(j,y)
                reduction+=pr*np.mean((mean(f,self.test)-mean(root,self.test))**2)
            self.assertAlmostEqual(scores[0],reduction,places=11)

    def test_holdout(self):
        for j in (0,8,12,14):
            (_,_,sale,test,other),truth,_=problem(23,j)
            for axis in (lambda x:x//16,lambda x:x%16):
                self.assertFalse(set(axis(test))&set(axis(sale)))
            self.assertEqual(len(set(np.r_[sale,test,other])),256)

    def test_late_reversal(self):
        root=Belief(self.space)
        for r in (1,0):
            for _ in range(32):
                root.observe(1,r)
        self.assertTrue(np.all(root.prob==.5))
        np.testing.assert_allclose(root.current()[0],np.exp(self.space.prior),atol=1e-12,rtol=0)
