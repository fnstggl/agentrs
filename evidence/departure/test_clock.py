"""D01 clock and range checks, compared to a worker-by-worker simulation."""
import unittest
from random import Random
from lab.departure import build, pack, evaluate, refit
from .host import systems, draw, simulate, initial, port


class TestClock(unittest.TestCase):
    def test_effect(self):
        line = ['serial', list(range(12)), []]
        blocked = ['block', list(range(12)), [0, 1, 2, 3]]
        burst = [[0, a, b]+[0]*10 for a, b in ((1, 6), (1, 1), (5, 1))]
        for spec, expected in ((line, [7, 8, 9]), (blocked, [7, 8, 13])):
            self.assertEqual(simulate((spec, 1), burst), expected)
            self.assertEqual(evaluate(build(spec).dump(), [burst]).tolist()[0], expected)

    def test_dynamics(self):
        rng = Random(723018)
        loads = [[[gap]+[d]*12 for _ in range(8)] for gap in (0, 72) for d in (0, 6)]
        loads += [draw(rng, 8) for _ in range(128)]
        for device in systems(600103).values():
            vm = build(device[0])
            raw = vm.dump()
            ans = [simulate(device, x) for x in loads]
            self.assertEqual((device[1]*evaluate(raw, loads)).tolist(), ans)
            self.assertEqual(refit(raw, loads, ans)[0], device[1])
            self.assertEqual([j*device[1] for j in vm.run(pack(loads)[1].tolist())[6::7]], ans[1])

    def test_port(self):
        for spec in systems(600104).values():
            ask = port(spec)
            with self.assertRaises(ValueError):
                ask(initial(1))
            for i in range(32):
                ask(initial(min(i, 1)))
            with self.assertRaises(ValueError):
                ask(initial(0))

    def test_invalid(self):
        for s in [['block', list(range(12)), [1]*4], ['join', [0]*12, []],
                  ['serial', list(range(12)), [1]], ['block', list(range(12)), [2, 4, 7, 11]]]:
            with self.assertRaises(ValueError):
                build(s)
        for lot in ([[0]+[0]*11], [[73]+[1]*12], [[0]+[8]*12], [[0]*13]*9):
            with self.assertRaises(ValueError):
                pack([lot])
