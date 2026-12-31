"""Verify every saved finite witness and reject mutations."""
from pathlib import Path
import json
import unittest
import numpy as np

if __package__:
    from . import affine_limit as a
else:
    import affine_limit as a


class TestLimit(unittest.TestCase):
    def test_reused(self):
        X=[[2,4,6]]*4
        y=[1.,8.,15.,22.]
        q=[[[0,1],[1,-1]],[[1,3],[1,-1]]]
        with self.assertRaisesRegex(ValueError,'reuse'):
            a.verify(X,y,q)

    def test_tolerance_includes_boundary(self):
        X=[[1,2,3]]*2
        with self.assertRaisesRegex(ValueError,'margin'):
            a.verify(X,[0.,5.],[[[0,1],[1,-1]]])

    def test_all_released_witnesses(self):
        table=json.loads(Path('changeover/check-balanced.json').read_bytes())
        d=json.loads(Path(__file__).with_name('affine_limit.json').read_bytes())
        rows={(z['g'],z['k']):z for z in table if z['k'] in a.c.LAWS[3:]}
        for z in d['records']:
            original=rows.pop((z['g'],z['k']))
            words=a.c.goals(z['g'])
            X=np.asarray([[sum(t%3==i for t in w) for i in range(3)] for w in words])
            self.assertEqual(z['labels'],a.c.sha(original['target']))
            self.assertEqual(z['goals'],a.c.sha(words))
            cap,margin=a.verify(X,original['target'],z['proof'])
            self.assertEqual((cap,margin),(z['upper'],z['min_contrast']))
            self.assertLess(cap,116)
        self.assertFalse(rows)


if __name__=='__main__':
    unittest.main()
