"""Compile pair_test.cpp first. Both the Python and native fits use the public prefix only."""
import ctypes as C
import os
import random
import unittest

from backlog.review import pair_cold


class PairChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = C.CDLL(os.environ.get('PAIR_TEST_LIB', 'work/.cache/backlog/pair_test.so'))
        cls.lib.fit_repeat.argtypes = [C.POINTER(C.c_int), C.c_int, C.POINTER(C.c_int)]
        cls.lib.fit_repeat.restype = None

    def test_direct_all_outputs(self):
        self.assertEqual(self.lib.test_pairs(), 0)

    def test_direct_conditioning(self):
        self.assertEqual(self.lib.test_conditioning(), 0)

    def test_python_program(self):
        g = random.Random(5735021)
        x = [[1]*12, [0]*12] + [[2*(1+i%13)+1]*12 for i in range(30)]
        for sample in range(128):
            gains = [0, 2*g.choice([-1, 1])] + g.choices([-2, -1, 1, 2], k=12)
            kind = sample % 4
            y = []
            for w in x:
                trace, held = [], []
                for tok in w:
                    k, bit = divmod(tok, 2)
                    d = 2*bit-1
                    z = sum(held) + (held[-1] if held else 0)
                    if kind >= 2:
                        z = (5 if kind == 2 or k == 4 else -5)
                    take = g.randrange(20) < 10+d*z
                    trace.append(1 if take else -1)
                    if take:
                        held = held[-2:] + [d*gains[k]]
                    elif kind == 1 and held:
                        held.pop()
                y.append(trace)
            for n in (16, 32):
                out = (C.c_int*17)()
                values = (C.c_int*(12*n))(*(v for row in y[:n] for v in row))
                self.lib.fit_repeat(values, n, out)
                expected = ([out[0], [], [], []] if out[0] >= 0 else
                            [-1, out[3:], [[3,4,0] if out[2] else [2,3,4], [1,2,3]], [2,1,1]])
                spec, info = pair_cold.solve(x[:n], y[:n])
                self.assertEqual(spec, expected)
                self.assertAlmostEqual(sum(info['mass'].values()), 1.)
                plus = minus = 1
                for w, ans in zip(x[:n], y[:n]):
                    held = []
                    for tok, a in zip(w, ans):
                        d = 2*(tok%2)-1
                        if out[0] >= 0:
                            z = -5 if out[0] and tok//2 == out[0] else 5
                        else:
                            z = sum(held)+(held[-1] if held else 0)
                            if a > 0:
                                held = held[-2:]+[d*spec[1][tok//2]]
                            elif out[2] and held:
                                held.pop()
                        plus *= 10+d*a*z
                        minus *= 10-d*a*z
                self.assertEqual(out[1], 1 if plus >= minus else -1)

    def test_reject_mixed(self):
        with self.assertRaises(ValueError):
            pair_cold.solve([[1]*12]*16, [[1]*12]*16)


if __name__ == '__main__':
    unittest.main()
