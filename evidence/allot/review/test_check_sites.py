"""Tamper tests for secondary sites and exact small intervention forecasts."""
from copy import deepcopy
from pathlib import Path
import unittest
import numpy as np
if __package__:
    from . import check_sites as s
    from . import check_invest as q
else:
    import check_sites as s
    import check_invest as q


class TestSites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder=Path('allot')
        cls.equation,cls.tags=s.checkpoints(folder)
        cls.input=s.v.archive(folder,'sites','challenge')[3]['caps']['16']
        cls.output=s.v.archive(folder,'grade-sites','challenge')[3]

    def proposed(self,row):
        return s.retained(row,row['bill']['evidence']['selected'],self.equation,None,self.tags)

    def test_sham(self):
        data=deepcopy(self.output)
        data['caps']['cold']['analytic_sham']['absolute']+=.01
        with self.assertRaisesRegex(ValueError,'secondary'):
            s.grades(data)

    def test_replacement(self):
        data=deepcopy(self.input)
        data['models']['middle_cut']['v'][1][0]+=1
        with self.assertRaisesRegex(ValueError,'retained choice'):
            self.proposed(data)

    def test_credit(self):
        data=deepcopy(self.input)
        data['bill']['paths']['scramble']['params']=self.tags['live']
        with self.assertRaisesRegex(ValueError,'checkpoint modes'):
            self.proposed(data)

    def test_cost(self):
        data=deepcopy(self.input)
        data['bill']['total_steps']-=1
        with self.assertRaisesRegex(ValueError,'work'):
            self.proposed(data)

    def test_offer(self):
        # Distinct positive or negative dot products and exact zero margins.
        rng=np.random.default_rng(51)
        choices=q.menu(rng,rng.standard_normal(16))[:6]
        draws=rng.integers(-4,5,(128,16))
        draws[0]=0
        for k in ('Queue','Flexible'):
            values,dispersion=q.discrete(choices,draws,k)
            self.assertTrue(np.isfinite(dispersion).all())
            words=[q.unpack(r) for r in choices]
            hist=np.zeros_like(values)
            for x in draws:
                a=x.reshape(2,8).tolist()
                y=s.v.direct(k,a,words)
                hist[np.arange(len(words)),y]+=1/128
            np.testing.assert_array_equal(hist,values)

    def test_forecast(self):
        d=dict(item=[[0],[0]],other=[[5],[2]],decision=1,sha='abc',candidates=[],prices=[8,2.5],
               proposals=192,draws=256,comparisons=147456,steps=12,law=0,dispersion=0,
               score=1,second=.5,predicted=[1,0],alt=[0,1])
        with self.assertRaisesRegex(ValueError,'distribution'):
            q.verify(d,dict(d,alt=[.5,.5]),d['item'])


if __name__=='__main__':
    unittest.main()
