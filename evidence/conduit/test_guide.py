import unittest
import numpy as np
from . import guide,host
from .buy import collect
from .effects import init
from .review.paths import footprint


class Guided(unittest.TestCase):
    def test_trajectory(self):
        for k in ('Through','Staged'):
            t=collect(*host.device(173,k),'density',53)
            x,y=t['x'],t['y']
            h=y[0][0]
            for par in (init(18),None):
                m,s,a=guide.affinity(x,y,par)
                spec,log=guide.propose(x,y,par,period=200,chains=12)
                self.assertEqual(spec[0],m)
                for v in log['bank']:
                    self.assertAlmostEqual(guide.feature(v['p'],m,s,a),v['score'])
                    z=host.response([m,v['p']],h,x)
                    self.assertEqual(int((z!=y).sum()),v['miss'])
                truth=footprint(k,spec[1])
                self.assertEqual(truth,footprint(k,guide.change(spec,log,'sham')[1]))
                self.assertNotEqual(truth,footprint(k,guide.change(spec,log,'cut')[1]))
                self.assertEqual(spec,guide.change(spec,log,'restore'))

    def test_no_labels(self):
        t=collect(*host.device(14,'Staged'),'uniform',4)
        args=guide.affinity(t['x'],t['y'],init(111))
        alt=guide.affinity(t['x'],(np.asarray(t['y'])^1).tolist(),init(111))
        for a,b in zip(args,alt):
            np.testing.assert_array_equal(a,b)
