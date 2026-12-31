import unittest,tempfile
import numpy as np
from pathlib import Path
from . import strip,teach


class Strip(unittest.TestCase):
    def test_minimal(self):
        for g in (31,32,33):
            f,_,_,d,i,j,h=strip.context(g,0,20)
            t,_,_,a=strip.settle(g,0,20,d,i,j,h)
            a=np.array(a)
            device=strip.draw(g,0,20)
            def on(z):
                return (strip.signals(device,z.reshape(20,1,8))^h)[:,0,1::2]
            self.assertTrue(on(a).all())
            self.assertTrue(all(x.bit_count()+y.bit_count()==d//6 for x,y in a.reshape(-1,2)))
            for b in range(d):
                for lag in (0,1):
                    z=a.copy()
                    z[:,:,lag]&=~(1<<b)
                    np.testing.assert_array_equal(on(z),a[:,:,lag]==z[:,:,lag])
            self.assertEqual(t[1].sum(),20*d)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as root:
            a,b=Path(root)/'first',Path(root)/'second'
            teach.advance(18,100,a)
            x=teach.advance(18,200,a)
            y=teach.advance(18,200,b)
            for k in x:
                for u,v in zip(x[k],y[k]):
                    self.assertEqual(teach.signature(*u),teach.signature(*v))
