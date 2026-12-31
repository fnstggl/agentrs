"""Fault fixtures for the independent bit-price review."""
import unittest
from pathlib import Path
import numpy as np
if __package__:
    from . import meter as m,deployment as d,frontier as f
else:
    import meter as m,deployment as d,frontier as f


class TestReadback(unittest.TestCase):
    def test_gamma(self):
        for r in range(-30,31):
            u=2*r if r>=0 else -2*r-1
            self.assertEqual(m.gamma(r),2*(u+1).bit_length()-1)

    def test_charge(self):
        self.assertEqual(m.tariff([[],[0],[0]])['actions'],8)
        for w in ([False],[0.],[576],[-1],[2]*11):
            with self.assertRaises(ValueError):
                m.tariff([w])

    def test_registry(self):
        for law,expected in [('Raw',[0,9,50,16]),('Delta',[0,9,90,14]),('Trend',[0,9,108,8])]:
            spec=dict(kind=law,v=m.NORMAL,level=0)
            graph=m.build(spec)
            self.assertEqual(m.counts(spec,m.FOUR),expected)
            self.assertEqual(m.execute(graph,m.FOUR)[0],expected)
            with self.assertRaises(ValueError):
                m.execute(graph+b' ',m.FOUR)
            with self.assertRaises(ValueError):
                m.execute(graph,[[0]*25])
            with self.assertRaises(ValueError):
                m.build(dict(spec,v=[0]*36))

    def test_old_context(self):
        w=[[15,16,15],[15,96,15],[15,96,0],[15,0]*12]
        for law in m.LAWS[3:]:
            spec=dict(kind=law,v=m.NORMAL,level=0)
            raw=m.counts(spec,w)
            self.assertNotEqual(raw[0],raw[1])
            self.assertEqual(m.execute(m.build(spec),w)[0],raw)
            other=dict(spec,v=[(i+2)%6 for i in spec['v']])
            self.assertEqual(raw,m.counts(other,w))

    def test_price_sign(self):
        for v,s in [(30,1),(-30,-1)]:
            a,b,d=m.rational([0],[v])
            self.assertEqual((a/d,b/d),(v,s))
        self.assertEqual(f.fit_line([0,3],[-25,-28]),[-25.,-1.])

    def test_anonymous_completion(self):
        # Test two active vacancies and the distinct symmetry of two unused classes.
        free=np.array([[1,1,0,0,0,0],[2,0,0,0,0,0]],np.uint8)
        self.assertEqual(f.total_completions(free,34),3)
        np.testing.assert_allclose(f.support_masses(free,34),[2/3,1/3])
        unseen=np.array([[6,6,0,0,0,0]],np.uint8)
        self.assertEqual(f.total_completions(unseen,24),462)

    def test_paid_corruption(self):
        a,b,c=[m.archive(Path('bitcost'),s,'passive')[3]
               for s in ('tapes','search','grade-search')]
        def run():
            d.case(a,b,c,'passive','search')
        run()
        for z,key,v in [(a['data']['y'],4,0),(a['bill']['32'],'fields',1),
                (b['caps']['16'],'sha',''),(b['caps']['16']['cost'],'cpu',16),
                (b['caps']['16']['bill']['Delta'],'inert',0),
                (c['caps']['frozen']['base']['values'],4,0),
                (c['caps']['cold']['local']['pred'],0,0),
                (c['caps']['16']['short'],'eligible',False)]:
            keep=z[key]
            z[key]=v
            with self.assertRaises(ValueError):
                run()
            z[key]=keep


if __name__=='__main__':
    unittest.main()
