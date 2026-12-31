import unittest
import numpy as np
from lab.integer_batch import Program,run
from . import host,port
from .records import RULES
from .compile import emit


def predict(s,x,y):
    return run(Program.load(emit(s)['raw']),port.stream(x,y))[:,::2]


class Protocol(unittest.TestCase):
    def test_independent(self):
        for g in (978981,978982,978983):
            for k in RULES:
                d=host.device(g,k)
                x,y,z=host.goals(g,k)
                np.testing.assert_array_equal(d['sign']*predict(host.reference(d),x,y),z)

    def test_failure(self):
        for k,z in [('Hold',-2),('Undo',4)]:
            d=host.device(980012,k)
            p=Program.load(emit(host.reference(d))['raw'])
            self.assertEqual(p.run([3,29,2,29,1,28,3])[-1],z)
            self.assertEqual(p.run([3])[-1],0)
            self.assertEqual(p.run([3,29,1,28,3])[-1],4 if k=='Hold' else 0)
            a=host.device(980012,'Hold')
            for w in port.OPEN:
                u=np.linspace(.1,.9,12)
                self.assertEqual(host.execute(d,w,u),host.execute(a,w,u))
        for key in range(14):
            m=Program.load(emit([key,[],[],[]])['raw'])
            self.assertEqual(m.run([3,29,2,29,1,28,3])[-1],m.run([3])[-1])

    def test_causal(self):
        r=np.random.default_rng(512109)
        x=r.integers(28,size=(40,24))
        y=2*r.integers(2,size=x.shape)-1
        for k in ('Hold','Undo'):
            s=host.reference(host.device(980150,k))
            f=predict(s,x,y)
            for j in range(24):
                u=y.copy()
                u[:,j:]*=-1
                np.testing.assert_array_equal(f[:,:j+1],predict(s,x,u)[:,:j+1])
            np.testing.assert_array_equal(f[::-1],predict(s,x[::-1],y[::-1]))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            emit([-1,[1]*14,[[1,2,3]]*2,[3,1,-1]])
        with self.assertRaises(ValueError):
            port.order([29]*12,3)
        with self.assertRaises(ValueError):
            port.history([[1]*12],[[0]*12])
