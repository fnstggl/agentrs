import unittest
import numpy as np
from exact import prospective,execute,risk
from grow import Bank,compile_dag,fit
from grammar import words
from lab.integer_batch import run
from lab.graph import Program

class Agreement:
    def predict(self,x):return -x[:,6]-.001*x[:,0]

class Tests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(13013)
        self.bank=Bank(rng.integers(31,size=(72,16)))
        self.ids=np.arange(8)
        self.y=rng.integers(2,size=8)
        self.critic=Agreement()

    def test_loss(self):
        s=np.array([[0,0,0,0],[0,1,0,1],[1,0,1,0],[0,0,1,1]])
        self.assertTrue(np.array_equal(risk(s,s),np.array([
              [0,.5,.5,.5],[0,0,0,.5],[0,0,0,.5],[0,.5,.5,0]])))
        m=risk(self.bank.s[:12],self.bank.s[20:30])
        for j in range(12):
            for k in range(10):
                best=min(np.mean(np.array(h)[self.bank.s[j]]!=self.bank.s[20+k])
                         for h in [[0,0],[0,1],[1,0],[1,1]])
                self.assertAlmostEqual(m[j,k],best)

    def test_branch(self):
        p=prospective(self.bank,self.ids,self.y,self.critic,force=True)
        self.assertEqual(len(p.options),64)
        self.assertEqual(p.evaluations,238*129)
        for a,prob,k0,k1,gain in p.options:
            self.assertTrue(0<=prob<=1)
            for bit,j in enumerate((k0,k1)):
                ix=np.append(self.ids,a)
                lab=np.append(self.y,bit)
                # Direct calculation independent of features and critic.
                h=fit(self.bank.s,ix,lab)
                err=(np.take_along_axis(h,self.bank.s[:,ix],1)!=lab).mean(1)
                self.assertEqual(int(np.argmin(err+.001*self.bank.depth)),j)
        selected=next(o for o in p.options if o[0]==p.offer)
        self.assertNotEqual(selected[2],selected[3])
        self.assertGreater(p.expected,0)
        for bit in (0,1):
            seen=[]
            action,j,ix,lab=execute(self.bank,self.ids,self.y,self.critic,
                                   lambda a:seen.append(a) or bit)
            self.assertEqual(seen,[p.offer])
            self.assertEqual(action,p)
            self.assertEqual(j,selected[2+bit])
            h=fit(self.bank.s[j:j+1],ix,lab)[0]
            vm=compile_dag(self.bank.g,self.bank.expr,j,h)
            actual=run(Program.load(vm.dump()),words(self.bank.x))[:,-1]
            self.assertTrue(np.array_equal(actual,h[self.bank.s[j]]))
        print('offer, P(1), two programs, predicted reduction',selected)

    def test_stop(self):
        action,j,ix,lab=execute(self.bank,self.ids,self.y,self.critic,
                                  lambda a:self.fail('read at stop'),price=1)
        self.assertIsNone(action.offer)
        self.assertEqual(j,action.current)
        self.assertEqual(len(ix),8)
        self.assertTrue(np.array_equal(lab,self.y))
        with self.assertRaises(ValueError):
            prospective(self.bank,[0,0],[1,1],self.critic)

if __name__=='__main__':unittest.main()
