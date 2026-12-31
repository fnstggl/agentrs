"""Falsification tests using only already archived purchases and assessments."""
from collections import Counter,defaultdict
from copy import deepcopy
from pathlib import Path
import unittest
if __package__:
    from . import envelope_check as review
else:
    import envelope_check as review


class TestRecords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder=Path('runoff')
        cls.ids,cls.tape,cls.old=list(review.tapes(folder))[3]
        strong=review.sealed(folder/'pooled')
        cls.receipts={h:strong['003.'+h]['data'] for h in review.PHASES}

    def test_prior(self):
        row=self.receipts['16']
        def valid(v):
            review.verify(v,self.ids,self.tape,self.old,'16',Counter())
        valid(row)
        for family,key in [('bill','cells'),('bill','blocks'),('bill','other_rejections'),
                           ('bill','decision_head'),('sha','posterior')]:
            broken=deepcopy(row)
            broken[family][key]=0
            with self.assertRaises(ValueError):
                valid(broken)
        broken=deepcopy(row)
        broken['bill']['profile_sse'][3]+=1.
        with self.assertRaises(ValueError):
            valid(broken)
        broken=deepcopy(row)
        broken['prefix']=self.receipts['32']['prefix']
        with self.assertRaises(ValueError):
            valid(broken)

    def test_grade(self):
        row=self.receipts['0']
        def valid(v):
            review.grade(self.ids,self.tape,self.receipts,v,Counter(),defaultdict(list))
        valid(row)
        for key in ('predictions','gain'):
            broken=deepcopy(row)
            broken['steps']['16']['posterior']['fits']['32'][key]=0
            with self.assertRaises(ValueError):
                valid(broken)


if __name__=='__main__':
    unittest.main()
