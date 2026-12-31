import unittest
from itertools import product,combinations
import numpy as np
from lab.reservation import build,fit,execute
from .host import world,evaluate,goals,device,NAMES
from .port import ORIGINAL,OPEN,prices
from .acquire import FIXED,sequence


class Reservation(unittest.TestCase):
    def test_exhaustive(self):
        # Three edges of a triangle, one tail and an idle symbol.
        pairs = [list(v) for v in combinations(range(10),2)]
        chosen = [[0,1],[1,2],[0,2],[2,3]]
        jobs = (chosen+[v for v in pairs if v not in chosen])[:24]
        x = [list(k)+[0]*9 for k in product(range(5),repeat=5)]
        for mode in ('reserve','fill'):
            expected = [evaluate((mode,jobs,0),w) for w in x]
            for edit in ('intact','sham'):
                np.testing.assert_array_equal(execute(build(mode,jobs,edit).dump(),x),expected)
            if mode=='fill':
                self.assertTrue(np.any(execute(build(mode,jobs,'spare').dump(),x)!=expected))
            self.assertTrue(np.any(execute(build(mode,jobs,'propagate').dump(),x)!=expected))

    def test_held(self):
        for g in (379205,379209):
            x = goals(g)
            for k in NAMES:
                env = world(g,k)
                vm = build(*env[:2])
                self.assertLessEqual(len(vm.ops),256)
                self.assertEqual(len(vm.initial),10)
                z = execute(vm.dump(),x)
                np.testing.assert_array_equal(z^env[2],[evaluate(env,w) for w in x])
                px = [evaluate(env,w) for w in OPEN]
                head = fit(execute(vm.dump(),OPEN),px)
                self.assertEqual(head.tolist(),[env[2],1-env[2]])

    def test_witness(self):
        vm = build('single',ORIGINAL)
        for k,x,y in (('Fill',[1,1],[1,0]),('Reserve',[1],[11])):
            env = world(320,k)
            def state(w):
                z = vm.initial
                for t in w:
                    z,_ = vm.step(z,t)
                return z
            self.assertEqual(state(x),state(y))
            self.assertNotEqual(evaluate(env,x+[1])[-1],evaluate(env,y+[1])[-1])

    def test_exchange(self):
        for k in NAMES:
            r = sequence('mix',device(world(379300,k)))
            self.assertEqual(r['prices']['32'],prices(32))
            self.assertEqual(r['log'][5]['work']['step'],
                             {'Reserve':'forest','Fill':'double'}.get(k,'single'))
            self.assertEqual(r,sequence('mix',device(world(379300,k))))

    def test_caps(self):
        for name in FIXED:
            ask = device(world(87,'Fill'))
            r = sequence(name,ask)
            self.assertRaises(ValueError,ask,OPEN[0])
            self.assertEqual(r['prices']['32'],prices(32))
            self.assertEqual(sequence(name,device(world(87,'Fill'))),r)
        self.assertRaises(ValueError,build,'fill',[[0,1]]*24)
        self.assertRaises(ValueError,build,'single',[[10]]*24)
        self.assertRaises(ValueError,fit,[[0]],[[3]])
        self.assertRaises(ValueError,device(world(87,'Fill')),[25]*14)
        self.assertEqual(fit([[1,1]],[[0,1]]).tolist(),[0,1])
