import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from . import gatetrain,gates,partial,grade
from .compile import emit


class Subsets(unittest.TestCase):
    def test_order(self):
        rng=np.random.default_rng(54123)
        x=rng.integers(30,size=(40,100))
        for m in (2,3):
            p=rng.permutation(30).tolist()
            bank=partial.evaluate([m,p],x)
            for mask in (0,1,5,10,22,31,47,63):
                log={'choice':{'gate':mask}}
                original=gates.issue([m,p],log,'gate')
                self.assertLessEqual(original['charge'],65536)
                self.assertEqual(original['raw'],gates.issue([m,p],log,'restore')['raw'])
                for method in ('gate','sham'):
                    v=gates.issue([m,p],log,method)
                    np.testing.assert_array_equal(grade.predict(v['raw'],x),bank[mask])
            for mask,mode in [(0,m+2),(63,m)]:
                np.testing.assert_array_equal(grade.predict(emit([mode,p])['raw'],x),bank[mask])

    def test_restart(self):
        with TemporaryDirectory() as d:
            a,b=Path(d)/'a',Path(d)/'b'
            gatetrain.advance(5,50,a)
            ra=gatetrain.advance(5,100,a)
            rb=gatetrain.advance(5,100,b)
            self.assertEqual(ra['snapshots'][100]['weights'],rb['snapshots'][100]['weights'])
            for i in (0,50):
                self.assertEqual((a/f'{i}-before.json').read_bytes(),(b/f'{i}-before.json').read_bytes())
            self.assertEqual(ra,gatetrain.advance(5,100,a))
