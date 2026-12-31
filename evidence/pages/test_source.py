import unittest
import numpy as np
from . import port,host,grade,exposure
from .records import RULES
from .compile import emit


class TestPage(unittest.TestCase):
    def test_vm(self):
        x=np.random.default_rng(12).integers(224,size=(19,48)).tolist()
        for k in RULES:
            s,sign=host.device(908,k)
            z=grade.bits(emit(s)['raw'],x)^sign
            self.assertEqual(z.tolist(),[host.answer((s,sign),w)for w in x])

    def test_contract(self):
        port.check(port.OPEN,[[0]*6]*2)
        for a in [[True]*6,[224]*6,[0]*7,[-1]*6]:
            with self.assertRaises(ValueError):
                port.order(15,a)
        for s in ([0,1,[]],[1,0,[]],[2,0,[list(range(7))]*4],[3,0,[]],[True,2,[]]):
            with self.assertRaises(ValueError):
                emit(s)

    def test_simple(self):
        for j in range(1,28):
            self.assertEqual(grade.bits(emit([1,j,[]])['raw'],[[7,8*j,0]]).tolist(),[[0,1,0]])
        self.assertEqual(grade.refit(emit([0,0,[]])['raw'],port.OPEN,[[1]*6,[1,0]*3]),1)

    def test_joint(self):
        a,b=[host.device(77,k)[0]for k in RULES[-2:]]
        exposure.distinguish(a,b)
        for w in port.OPEN:
            self.assertEqual(host.answer((a,0),w),host.answer((b,0),w))

    def test_prefix(self):
        for k in RULES:
            d=host.device(775,k)
            x=host.paths(775)[0][0]
            self.assertEqual(host.answer(d,x[:6]),host.answer(d,x)[:6])
            self.assertEqual(len(host.noise(775)),32)
