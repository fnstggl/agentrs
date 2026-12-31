"""Adversarial fixtures for independent pulse replay."""
from pathlib import Path
import unittest
import numpy as np
if __package__:
    from . import check_traces as t,check_reading as r,check_deploy as d,check_variance as q
else:
    import check_traces as t,check_reading as r,check_deploy as d,check_variance as q


class Readback(unittest.TestCase):
    def test_prices(self):
        self.assertEqual(t.tariff([[],[3],[3]])['actions'],8)
        for bad in ([-1],[64],[True],[0.],[0]*11):
            with self.assertRaises(ValueError):
                t.tariff([bad])

    def test_meter(self):
        self.assertEqual(r.refit([0],[-41]),(-41,-1))
        self.assertEqual(r.refit([0,0],[31,33]),(32,1))
        self.assertEqual(r.refit([0,2048],[-31,-36]),(-31.5,-2))

    def test_old_value(self):
        words=[[],[0],[0,0],[0,32],[0,48,48],[0,16]*8]
        vector=[32]*16
        for k,expected in [('Follow',[0,1,1,2,2,61]),('Bridge',[0,1,2,1,9,16])]:
            p=r.build(dict(kind=k,v=vector))
            z,_=r.execute(p,words)
            self.assertEqual(z,[q*1024 for q in expected])
            with self.assertRaises(ValueError):
                r.execute(p+b' ',words)
            with self.assertRaises(ValueError):
                r.execute(p,[[0]*17])

    def test_conditional(self):
        words=t.schedule('coverage')
        left=[12]*16
        right=left.copy()
        left[15]=8
        right[15]=16
        for k in t.LAWS[3:]:
            self.assertEqual([t.energy(k,left,w) for w in words],
                             [t.energy(k,right,w) for w in words])
            self.assertNotEqual(t.energy(k,left,[15]),t.energy(k,right,[15]))

    def test_terms(self):
        w=[0,16,58,15,47,31,63,18,2,0]
        v=[i-11 for i in range(16)]
        values=[i*i for i in v]+[v[i]*v[j] for i,j in q.CROSS]
        for law in q.DYNAMIC:
            self.assertEqual(q.moments(tuple(w),law)@values,t.energy(law,v,w))

    def test_rank(self):
        a=t.archive(Path('pulses'),'tapes','variance')[0]['data']
        rec=a['events'][4]
        q.decision(a['x'][:4],a['y'][:4],rec)
        rec['second']['index']=rec['chosen']['index']
        with self.assertRaises(ValueError):
            q.decision(a['x'][:4],a['y'][:4],rec)

    def test_corruption(self):
        a,b,c=(t.archive(Path('pulses'),s,'passive')[0]
               for s in ('tapes','inverse','grade-inverse'))
        def run():
            d.case(a,b,c,'passive',d.METHODS['inverse'])
        run()
        for rec,field,value in [(a['data']['y'],4,.4),(a['bill']['16'],'requests',32),
              (b['caps']['16'],'sha',''),(b['caps']['16']['cost'],'cpu',16),
              (b['caps']['16']['models']['base'],'v',[1]*16),
              (c['caps']['frozen']['base'],'sha',''),
              (c['caps']['cold']['base']['pred'],0,0),
              (c['caps']['cold']['base'],'hits',-1)]:
            old=rec[field]
            rec[field]=value
            with self.assertRaises(ValueError):
                run()
            rec[field]=old


if __name__=='__main__':
    unittest.main()
