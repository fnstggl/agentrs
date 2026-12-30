import unittest
from lab.contrast import *
from lab.contrast_host import make
from lab.contrast_panel import run
from lab.propagation_host import goals

class Contrast(unittest.TestCase):
    def test_factor(self):
        d={(1,1):2,(2,1):-4,(3,1):0,(1,2):3,(1,3):-2}
        self.assertEqual(recover(d),(1,-2,0))
        self.assertIn(-6,forecast(d,(2,2)))
        self.assertEqual(recover({(1,3):0}),())

    def test_change(self):
        a,b=[acquire(make(1003,k)) for k in ('keep','collision')]
        self.assertEqual(a[1][:8],b[1][:8])
        self.assertEqual(a[2][0],b[2][0])
        self.assertFalse(a[0][1])
        self.assertTrue(b[0][1])

    def test_program(self):
        ask=make(1003,'mixed')
        g,r,t=acquire(ask)
        p,h=deploy(g,r[:16])
        xs=goals(1003)[:6]
        y,z=run([p.dump(),cut(p).dump()],xs)
        self.assertEqual(y,list(map(ask,xs)))
        self.assertNotEqual(y,z)

    def test_freeze(self):
        g,r,t=acquire(make(1003,'signed'))
        p,h=deploy(g,r[:16])
        q,k=deploy(g,[(w,-y) for w,y in r])
        self.assertEqual(h,[-v for v in k])
        for x,y in zip(p.ops,q.ops,strict=True):
            if x!=y:
                self.assertEqual(x[0],'affine')
                self.assertEqual(x[2],-y[2])
