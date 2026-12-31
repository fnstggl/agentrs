"""Edge timing, operative treatment, tied decisions and linked receipts."""
from pathlib import Path
import unittest
import json
import numpy as np
if __package__:
    from . import guide_read as d
else:
    import guide_read as d


class TestGuide(unittest.TestCase):
    def test_delays(self):
        rng=np.random.default_rng(801447)
        x=rng.integers(1<<30,size=(32,8))
        x[:,0]=d.c.FULL
        wiring=rng.permutation(30).tolist()
        for mode in [1,2]:
            bit=d.play(wiring,mode,d.bitplane(x))
            signal=d.c.feature([mode,wiring],x)
            self.assertEqual(bit,d.pack(signal))
            self.assertTrue(np.all(signal[:,0]==int(mode==1)))

    def test_intervention(self):
        p=list(range(30))
        s=np.zeros(60)
        a=np.zeros((60,60))
        a[6+30,13]=a[13,6+30]=3
        a[11+30,12]=a[12,11+30]=2
        a[7+30,14]=a[14,7+30]=1
        self.assertEqual(d.reward(p,2,s,a),(3.,[13,14]))
        self.assertEqual(d.reward(p,1,s,a),(0.,[12,14]))
        raw=[2,p]
        before=d.canonical(raw)
        q=p.copy()
        q[0],q[5]=q[5],q[0]
        self.assertNotEqual(before,d.canonical([2,q]))
        self.assertTrue(d.equivalence([2,q],raw)[0])
        q[13],q[14]=q[14],q[13]
        self.assertFalse(d.equivalence([2,q],raw)[0])

    def test_ranking(self):
        obj=dict(bank=[dict(miss=m,score=s) for m,s in ((2,1),(2,3),(3,7))],
                 error=2,index=1)
        report=d.ranking(obj,[90,71,99])
        self.assertEqual(report['chosen'],71)
        self.assertEqual(report['tied_max'],90)
        self.assertEqual(report['mean'],80.5)
        self.assertEqual(report['extra_paid'],1)
        self.assertEqual(report['any_max'],99)
        obj['index']=0
        with self.assertRaisesRegex(ValueError,'selected'):
            d.ranking(obj,[90,71,99])

    def test_identity(self):
        folder=Path(__file__).resolve().parent
        path=json.loads((folder/'guide_paths.json').read_text())
        score=json.loads((folder/'guide_read.json').read_text())
        for buyer,v in score['receipts'].items():
            self.assertEqual(v['lock'],path['locks'][buyer])
        self.assertEqual(score['stats']['finalists'],path['stats']['chains'])
        self.assertEqual(score['stats']['entries'],path['stats']['launches'])
        self.assertEqual(score['stats']['programs'],1440)
        self.assertEqual(score['stats']['grades'],2480)
        upper=json.loads((folder/'guide_upper.json').read_text())
        self.assertEqual(upper['counter']['finalists'],path['stats']['chains'])
        for key,row in upper['upper'].items():
            buyer,law,phase=key.split('/')
            bank=score['receipts'][buyer]['comparisons'][law]['guided'][phase]
            self.assertTrue(all(bank[k]==row[k] for k in ('first','chosen','any_max','tied_max')))
            self.assertGreaterEqual(row['all_arms'],row['any_max'])
            self.assertEqual(path['earliest_trial'][key]['cases'],8)


if __name__=='__main__':
    unittest.main()
