"""Challenges to the coating replay and constant-tape adapter."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import unittest

if __package__:
    from . import check_pilot as p
else:
    import check_pilot as p


class TestPilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path('coating/isolated_coating')
        _,data=p.read(root)
        cls.active=data['013.infer']['record']

    def test_acquisition(self):
        p.acquire(self.active,5791,Counter())
        with self.assertRaises(ValueError):
            p.acquire(self.active,self.active['key'],Counter())
        for field in ('forecast','menu','selection','values'):
            row=deepcopy(self.active)
            row['buy'][0][field]=None
            with self.assertRaises(ValueError):
                p.acquire(row,5791,Counter())
        row=deepcopy(self.active)
        row['checks']['16']['winner'][0]+=1
        with self.assertRaises(ValueError):
            p.acquire(row,5791,Counter())

    def test_ties(self):
        ix,flat=p.selection([[9]*128])
        self.assertEqual(ix,[0,1,2,3])
        self.assertTrue(flat)
        ix,flat=p.selection([[2,2,2,2,2],[5,2,-1,2,7]])
        self.assertEqual(ix,[4,0,2,1])
        self.assertFalse(flat)

    def test_fits(self):
        m=[17]*32+[34,35]
        y=[-29]*32
        pred=[-58,-60]
        record=dict(rank=1,w=[.1,1.7],pred=p.w.sha(pred),bill=[16,16,0],q=[2,2,0])
        self.assertEqual(p.verify_fit(record,m,y,pred,16),1)
        for field,value in [('rank',2),('pred','x'),('q',[2,1,1]),('w',[0,1.7])]:
            with self.assertRaises(ValueError):
                p.verify_fit({**record,field:value},m,y,pred,16)

    def test_control_profiles(self):
        x=[[0],[0,0],[0,0,0],[0,1]*3]
        for k in ('Keep','Offset'):
            m=p.measures([k,[]],x)
            for a in range(9,24):
                y=[p.w.value(v,a,4,-1) for v in m]
                self.assertEqual(p.options(x,y),{(k,a,4):m})


if __name__=='__main__':
    unittest.main()
