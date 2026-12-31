"""Tamper checks for the retained hypotheses and frozen endpoint."""
from copy import deepcopy
from pathlib import Path
import unittest
if __package__:
    from . import check_locked as d
else:
    import check_locked as d


class TestLocked(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tape,cls.fit,cls.end=[d.v.archive(Path('allot'),k,'blind')[4]
                                for k in ('tapes','search','grade-search')]
        cls.names=set(cls.fit['caps']['16']['models'])

    def test_structure(self):
        self.assertFalse(d.valid('Flexible',[[0]*8,[-65]+[1]*7]))
        self.assertFalse(d.valid('Queue',[[0]*8,[True]+[0]*7]))
        self.assertFalse(d.valid('Binding',d.v.LOW))

    def test_commitment(self):
        f=deepcopy(self.fit)
        f['caps']['16']['sha']=f['caps']['32']['sha']
        with self.assertRaisesRegex(ValueError,'prefix'):
            d.verify(self.tape,f,self.end,'blind',self.names)

    def test_graph(self):
        f=deepcopy(self.fit)
        first=next(iter(f['caps']['16']['models'].values()))
        first['bytes']-=1
        with self.assertRaisesRegex(ValueError,'artifact'):
            d.verify(self.tape,f,self.end,'blind',self.names)

    def test_readout(self):
        r=deepcopy(self.end)
        first=next(iter(r['caps']['frozen'].values()))
        first['sha']='0'*64
        with self.assertRaisesRegex(ValueError,'frozen'):
            d.verify(self.tape,self.fit,r,'blind',self.names)

    def test_overrun(self):
        f=deepcopy(self.fit)
        f['caps']['16']['cost']['cpu']=15.01
        with self.assertRaisesRegex(ValueError,'eligibility'):
            d.verify(self.tape,f,self.end,'blind',self.names)

    def test_censor(self):
        a=(103,0,0)
        b=(104,0,0)
        stats=d.collect([[a,a,b],[b,a,a]]*4)
        self.assertEqual(stats['frozen']['censored'],4)
        self.assertEqual(stats['cold']['censored'],0)
        self.assertEqual(stats['frozen']['capped'],24)
        self.assertEqual(stats['cold']['capped'],24)


if __name__=='__main__':
    unittest.main()
