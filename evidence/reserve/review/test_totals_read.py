"""Negative controls for grouped aggregation. No fitted model required."""
import unittest

if __package__:
    from .totals_read import N, band, counts, fee, good, joined, paid, same, sign
else:
    from totals_read import N, band, counts, fee, good, joined, paid, same, sign


class Fixture(unittest.TestCase):
    def test_denominator_and_orientation(self):
        item=dict(head=[1,0],confusion=[[0,N//2],[N//4,N//4]],full=1.,subset=.5,
                  q=.75,inverse=.25,ok=True,unavoidable=N//4)
        self.assertEqual(counts(item),3*N//4)
        for key,val in [('head',[0,1]),('inverse',.75),('subset',.25),('ok',False),('q',75)]:
            self.assertRaises(ValueError,counts,dict(item,**{key:val}))
        self.assertEqual(counts(dict(item,ok=False,full=0.,subset=0.,inverse=0.,q=0.)),0)

    def test_paired_order_and_width(self):
        d=[1.,0.,1.,-1.,0.,-1.,.5,.5]
        z=band(d,2)
        self.assertEqual(z['independent_blocks'],[.5,0.,-.5,.5])
        self.assertEqual(z['mean'],.125)
        self.assertRaises(ValueError,same,z,band(d))
        self.assertRaises(ValueError,same,z,band([-x for x in d],2))
        self.assertRaises(ValueError,band,d[:7])
        self.assertEqual(band([0.]*8,1,-30.,27.)['interval'],[-30.,27.])

    def test_shared_charge(self):
        a=dict(cpu=2.,wall=3.,kib=300000)
        b=dict(cpu=3.,wall=4.,kib=524288)
        self.assertTrue(good(joined(a,b)))
        self.assertFalse(good(joined(a,b,a)))
        self.assertFalse(good(dict(b,kib=524289)))

    def test_history(self):
        x=[[0]*14,[1]+[0]*13]+[[j]*14 for j in range(2,6)]
        y=[[0]*14]*6
        row=dict(x=x,y=y,sha=sign([x,y]),prices=fee(6))
        paid(row,6)
        self.assertRaises(ValueError,paid,dict(row,prices=fee(16)),6)
        self.assertRaises(ValueError,paid,dict(row,x=x[:2]+x[:1:-1]),6)


if __name__=='__main__':
    unittest.main()
