"""Read-only adverse checks against the first delayed public tape and tiny scoring examples."""
from copy import deepcopy
from pathlib import Path
import unittest

if __package__:
    from . import verify_preferences as v
else:
    import verify_preferences as v


class TestReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path('aliases')
        cls.original=v.p.read(cls.root,'tapes','delayed')[0]
        cls.common=v.p.read(cls.root,'tapes','pooled')[0]['data']

    def test_price(self):
        unit=deepcopy(self.original)
        v.metering(unit,self.common)
        unit['data']['prices']['16']['settings']+=1
        with self.assertRaisesRegex(ValueError,'charge'):
            v.metering(unit,self.common)

    def test_reply_even_with_new_hash(self):
        unit=deepcopy(self.original)
        d=unit['data']
        d['y'][-1]^=1
        d['hash']=v.r.sha([d['x'],d['y']])
        with self.assertRaisesRegex(ValueError,'reply'):
            v.metering(unit,self.common)

    def test_query_commitment(self):
        unit=deepcopy(self.original)
        unit['data']['events'][10]['prefix']='wrong'
        with self.assertRaisesRegex(ValueError,'next question'):
            v.metering(unit,self.common)

    def test_late_role(self):
        unit=deepcopy(self.original)
        e=unit['data']['events'][13]
        e['reverse']=not e['reverse']
        with self.assertRaisesRegex(ValueError,'role'):
            v.metering(unit,self.common)

    def test_reopening_cannot_rescue_censoring(self):
        cells=[[116,110,109],[100,116,0],[115,115,128],[128,128,128]]*2
        rows=[{name:t for name in v.NAMES} for t in cells]
        summary=v.summarize({'A':rows})['A']['live']
        self.assertEqual(summary[1],[4,4,4])
        self.assertEqual(summary[2],[16,32,33,16]*2)


if __name__=='__main__':
    unittest.main()
