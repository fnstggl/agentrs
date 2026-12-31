import json
import unittest
from work.route import canonical
from .control import streams,acquire
from .benchmark import grade,extended
from .host import witness,port
from .test_control import raw


class Locked(unittest.TestCase):
    def test_reopen(self):
        g,k = 739223,'guard'
        r = acquire(port(g,k),'active',*streams(g,'active'),raw)
        tape = json.loads(canonical(r))[0]
        def dummy(x,y,scale):
            self.assertEqual(scale,10)
            return raw(x,y)
        extra = json.loads(canonical(extended(tape,dummy)))[0]
        both = {}
        for n in (16,32):
            out = grade(g,k,tape,n)[0]['scores']
            other = grade(g,k,tape,n,extra)[0]['scores']
            self.assertEqual(out['witness-'+str(n)]['loss'],0)
            self.assertEqual(out['start-16'],other['extended-16'])
            both[n] = out
        self.assertEqual(both[16]['fixed-16']['sha'],both[32]['fixed-16']['sha'])
        self.assertNotIn('fixed-32',both[16])
        self.assertIn('fixed-32',both[32])
        self.assertEqual(witness(g,k)[1],both[32]['witness-32']['sign'])
        tape['y'][29][0] += 1
        self.assertEqual(grade(g,k,tape,16)[0]['scores'],both[16])
        with self.assertRaises(ValueError):
            grade(g,k,tape,32)
