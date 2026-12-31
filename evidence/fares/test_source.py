import unittest
import numpy as np
from lab.graph import Program
from lab.integer_batch import run
from . import host,port,grade,exposure
from .compile import emit
from .records import RULES


class TestFare(unittest.TestCase):
    def test_correct(self):
        words=np.random.default_rng(624).integers(96,size=(50,18)).tolist()
        for k in RULES:
            s,_=host.device(613,k)
            raw=emit(s)['raw']
            self.assertEqual(run(Program.load(raw),words).tolist(),[list(host.journey(s,w))for w in words])
            self.assertEqual(grade.totals(raw,words).tolist(),[host.answer((s,1),w)for w in words])

    def test_validity(self):
        for k in RULES[-2:]:
            s=host.device(912,k)[0]
            self.assertEqual(host.answer((s,1),[1,2]),1)
            self.assertEqual(host.answer((s,1),[1,3]),2)
            self.assertEqual(host.answer((s,1),[1,1,1]),2 if k=='Issue'else 1)
        exposure.witnesses(811)

    def test_sign(self):
        body=emit([0,0,[]])
        for y,sign in [([0,0],1),([-7,-5],-1),([-4,-1],1),([6,5],1)]:
            self.assertEqual(grade.refit(body['raw'],port.OPEN,y),sign)

    def test_cost(self):
        z=exposure.upper(np.array([1]*512),np.array([0]*200+[3]*312))
        self.assertEqual(z['points'],2048-600)

    def test_contract(self):
        for w in ([96]*8,[-1]*8,[1]*7,[True]*8):
            with self.assertRaises(ValueError):
                port.order(2,w)
        for s in ([1,24,[]],[0,3,[]],[2,0,[list(range(6))]*4],[3,1,[]]):
            with self.assertRaises(ValueError):
                emit(s)
        with self.assertRaises(ValueError):
            port.check(port.OPEN,[0,9])

    def test_corruption(self):
        f=host.meter(([0,0,[]],-1),[1,3])
        self.assertEqual(f(port.OPEN[0],0),0)
        self.assertEqual(f(port.OPEN[1],1),-2)
