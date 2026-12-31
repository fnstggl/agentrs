"""Reject altered crossover commitments, loss accounting and fold predictions."""
import copy
import gzip
import json
import unittest
if __package__:
    from . import read_credit as C
else:
    import read_credit as C


class Holdout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def one(key):
            return json.loads(gzip.decompress((C.R.W.HERE/(key+'.json.gz')).read_bytes()))[3]
        cls.r,cls.c=one('reuse'),one('credit')

    def test_generator(self):
        log=self.c['generator']
        C.generator(log,self.r['arms'])
        for key,value in [('count',144),('force',False),('ticks',0)]:
            with self.assertRaises(ValueError):
                C.generator(dict(log,**{key:value}),self.r['arms'])

    def test_predictions(self):
        def check(rows):
            return C.held(self.r['tape'],self.r['arms'],rows)
        self.assertEqual(check(self.c['folds']),self.c['loss'])
        rows=copy.deepcopy(self.c['folds'])
        rows[0]['training'][2]=2
        with self.assertRaises(ValueError):
            check(rows)
        for k in ('sha','head','forecasts','loss','bank'):
            rows=copy.deepcopy(self.c['folds'])
            rows[2]['out']['intact'][k]=None
            with self.assertRaises(ValueError):
                check(rows)


if __name__=='__main__':
    unittest.main()
