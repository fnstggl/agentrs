"""Synthetic checks of chronology, mask linkage, pairing and censoring."""
import unittest
if __package__:
    from . import early_read as e,aggregate_read as r
else:
    import early_read as e,aggregate_read as r

m=e.m


class Table(unittest.TestCase):
    def test_opening(self):
        e.check_anchor(m.OPEN[:1])
        e.check_anchor(m.OPEN)
        with self.assertRaises(ValueError):
            e.check_anchor([m.OPEN[0],[0]*6+[4096,0]])

    def test_censoring(self):
        # A miss, a hit at 32, a hit then a reversal and five hits at zero.
        panel={n:[0.,.9*int(n==32),.95*int(n==16),*([1.]*5)] for n in r.TIMES}
        cross,counts=r.crossing(panel)
        self.assertEqual(cross['first'],[None,32,16,0,0,0,0,0])
        self.assertEqual(counts,[1,1,1,1])
        self.assertEqual(cross['mean_capped'],18*80/8)
        self.assertEqual(cross['solved'],7)

    def test_mask(self):
        t=dict(x=[[0]*8],y=[[0.]*8],ok=True)
        z=dict(raw='program',sha=m.sha(b'program'),cost=dict(cpu=4.5,kib=8,wall=5.))
        row=dict(mask='0100'*128,hits=128,first=64,tail=0,artifact=z['sha'],
                 prefix=m.sha([t['x'],t['y']]),ok=True,q=128/2048,
                 fee=dict(cpu=.5,kib=4,wall=2.))
        self.assertEqual(r.rating(t,z,row,1),128/2048)
        with self.assertRaises(ValueError):
            r.rating(t,z,dict(row,mask='0001'*128),1)
        with self.assertRaises(ValueError):
            r.rating(t,z,dict(row,prefix='bad'),1)
        row['fee']['cpu']=.51
        with self.assertRaises(ValueError):
            r.rating(t,z,row,1)
        self.assertEqual(r.rating(t,z,dict(row,ok=False,q=0.),1),0.)

    def test_effect(self):
        a=[0.,1.]*4
        b=[0.]*8
        label='trial/key'
        expected=r.effect(a,b)
        self.assertEqual(expected,[a,50.,-100,100])
        for bad in ((b,a),(a[::-1],b)):
            with self.assertRaises(ValueError):
                r.contrasts([(label,*bad)],{label:expected})
        with self.assertRaises(ValueError):
            r.contrasts([(label,a,b)]*2,{label:expected})

    def test_pair_ceiling(self):
        a=[0.,1.]*4
        b=a[::-1]
        self.assertEqual(r.upper(a,b),[1.]*8)
        self.assertEqual(max(r.percent(a),r.percent(b)),50.)
