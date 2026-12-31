"""Threshold, calibration and input-isolation fixtures for the curve reader."""
import unittest

if __package__:
    from . import curve_check as c
else:
    import curve_check as c


class Tests(unittest.TestCase):
    def test_discrete_threshold(self):
        self.assertEqual(c.path([230]*7),(None,32,False))
        self.assertEqual(c.path([230]*6+[231]),(32,32,False))
        self.assertEqual(c.path([231,230,231,231,231,231,231]),(0,0,True))
        self.assertEqual(c.path([0,0,0,231,231,231,231]),(4,4,False))

    def test_early(self):
        empty = c.choose([],[],{})
        self.assertEqual(empty,({a:c.gc.p.LINEAR for a in c.POLICIES},{}))
        for sign in (0,1):
            y = [1-sign,sign]
            self.assertEqual(c.choose(c.gc.OPEN[:1],y[:1],{}),empty)
            self.assertEqual(c.choose(c.gc.OPEN,[y[0]]*2,{}),empty)
            route,work = c.choose(c.gc.OPEN,y,{})
            self.assertEqual((route,work),({a:c.gc.ROUTE for a in c.POLICIES},{}))
            z,_ = c.rate(c.gc.p.LINEAR,[1]+[0]*256,y[:1],[sign]*256)
            self.assertEqual((z['sign'],z['hits']),(sign,256))

    def test_orientation(self):
        w = {a:[1/8]*8 for a in c.POLICIES}
        x,y = c.gc.fixed()[:4],[1,1,1,0]
        programs,work = c.choose(x,y,w)
        self.assertEqual((programs,work),c.choose(x,[1-r for r in y],w))
        self.assertEqual(work['stats']['paid_check_steps'],4096)
        self.assertEqual(len({c.wire(m) for m in programs.values()}),1)
        self.assertEqual(c.choose(x,[1,1,0,0],w),c.choose([],[],{}))
        with self.assertRaisesRegex(ValueError,'prefix size'):
            c.choose(x,y[:2],w)

    def test_mutation(self):
        a = dict(sha='123',hits=256,paid=[0,2],sign=0,answers=[1]*256)
        saved = dict(scores={'candidate':a})
        row = dict(graph='123',hits=256,paid=[0,2],sign=0)
        c.crosscheck('fixture','candidate',saved,row,[1]*256)
        a['answers'][-1] = 0
        with self.assertRaisesRegex(ValueError,'predictions'):
            c.crosscheck('fixture','candidate',saved,row,[1]*256)


if __name__=='__main__':
    unittest.main()
