import unittest
import numpy as np
from lab.credit import branch_loss
from lab.rollout import panel
from lab.cost import Meter
from lab.reader import Reader
from lab.worlds.bench import READ,press,STOP
from lab.schema import Decision


class Script(Reader):
    def choose(self,v):
        # Second decision must be recomputed after every intervention.
        a=READ if any(z[1]!=z[-1] for h,z in v.items if z[0]==0) else STOP
        return Decision(a,((.5,),)*len(v.legal)),[]


class Credit(unittest.TestCase):
    def test_gradient(self):
        b=panel(211,1,2)[0]
        v=b.reset()
        p=Script()
        p.begin(v)
        before=p.data.copy()
        m=Meter()
        def run(z=0.,reward=1.):
            return branch_loss(b,p,press(0),z,m,lambda t,q:reward)
        r=run()
        self.assertEqual(r.actions,((press(0),READ),(STOP,),(press(0),STOP)))
        self.assertEqual((v,b.buttons,p.data),(b.observe(),0,before))
        self.assertEqual(m.bill().fits,3)
        self.assertAlmostEqual((run(.0001).loss-run(-.0001).loss)/.0002,r.grad,places=7)
        q=branch_loss(b,p,press(0),0.,m,lambda table,cases:float(len(cases)>0),
                      payoff=lambda x,seq:x-.2*int(seq[-1]==READ))
        self.assertGreater(q.grad,r.grad)
        self.assertEqual(q.actions,r.actions)
        self.assertEqual(run(),r)
