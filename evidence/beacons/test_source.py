import unittest
import numpy as np
from lab.integer_batch import run,Program
from . import host,port
from .compile import emit
from .records import RULES


def program(s):
    return Program.load(emit(s)['raw'])


class Indicator(unittest.TestCase):
    def test_reference(self):
        for g in range(990302,990305):
            for k in RULES:
                d=host.device(g,k)
                x,y,z=host.goals(g,k)
                f=run(program(host.reference(d)),port.stream(x,y))[:,::2]
                np.testing.assert_array_equal(d['sign']*f,z)

    def test_no_lookahead(self):
        r=np.random.default_rng(349018)
        s=[-1,[[*map(int,r.choice([j for j in range(10) if j!=i],size=2,replace=False)),
                   int(r.integers(-4,5))] for i in range(10)]]
        x=r.integers(20,size=(20,20))
        y=r.choice([-1,1],size=x.shape)
        p=program(s)
        f=run(p,port.stream(x,y))[:,::2]
        for j in range(20):
            v=y.copy()
            v[:,j:]*=-1
            np.testing.assert_array_equal(f[:,:j+1],run(p,port.stream(x,v))[:,::2][:,:j+1])
        np.testing.assert_array_equal(f[::-1],run(p,port.stream(x[::-1],y[::-1]))[:,::2])
        self.assertTrue(np.isin(f,[-1,0,1]).all())

    def test_witness(self):
        d=dict(addresses=list(range(10)),stripe=None,sign=1)
        # Target 1, neighbors 0 and 2. Neither the poll token nor
        # its single-bit polarity distinguishes prior outcomes.
        for k,truth in [('Recent',[1,1]),('Agreement',[-1,1]),('Keep',[1,1])]:
            v=dict(d,law=k)
            p=program(host.reference(v))
            self.assertEqual([p.run([1,a,5,21,3])[-1] for a in (20,21)],truth)
            self.assertEqual([p.run([1,a,3])[-1] for a in (20,21)],
                             [-1,1] if k=='Recent' else [0,0] if k=='Agreement' else [1,1])
            for w in port.OPEN:
                if k!='Keep':
                    self.assertEqual(host.execute(v,w,[.2]*12)[1],[0]*12)

    def test_boundary(self):
        with self.assertRaises(ValueError):
            port.order([0]*12,0)
        with self.assertRaises(ValueError):
            port.history([[1]*12],[[0]*12])
        with self.assertRaises(ValueError):
            port.stream([[3]],[[0]])
        with self.assertRaises(ValueError):
            emit([-1,[[2,2,1]]*10])
