"""Run from evidence with python -m unittest pyramid.review.test_tree_bounds."""
from itertools import combinations, product
from random import Random
import unittest

if __package__:
    from . import tree_bounds as b
else:
    import tree_bounds as b


def push(x, old):
    direct, left = list(x), []
    while len(direct) > 1:
        current = []
        for a, e, c in zip(*[iter(direct)]*3):
            q, r = divmod(a+e+c+old[len(left)], 3)
            current.append(q)
            left.append(r)
        direct = current
    return direct[0], left


class Bounds(unittest.TestCase):
    def test_distinguish(self):
        # All legal path codes, including changes at several levels at once.
        ind = b.tree(b.WIRE)
        for i in range(9):
            states = []
            for p, q, r in product(range(3), repeat=3):
                u = [0]*13
                u[i], u[i//3+9], u[12] = p, q, r
                v = b.realize(u)
                self.assertEqual(push(v, [0]*13), (0, u))
                self.assertTrue(max(v) <= 6)
                states.append(u)
            for s, t in combinations(states, 2):
                x, winner = b.distinguish(s, t)
                for j, state in enumerate((s, t)):
                    correct = int(j == winner)
                    self.assertEqual(push(x, state)[0], correct)
                    self.assertEqual(b.meter('Carry', ind, 0, [b.realize(state), x]),
                                     [0, correct])
        r = Random(191)
        for _ in range(100):
            p, q = ([r.randrange(3) for _ in range(13)] for _ in (1, 2))
            for u in (p, q):
                self.assertEqual(push(b.realize(u), [0]*13), (0, u))
            v, j = b.distinguish(p, q)
            self.assertEqual([push(v, u)[0] for u in (p, q)], [1-j, j])

    def test_queries(self):
        r = Random(240)
        for _ in range(3):
            w = r.sample(b.WIRE, 27)
            z = b.tree(w)
            swapped = sum((w[j:j+9][::-1] for j in (9, 0, 18)), [])
            self.assertEqual(z, b.tree(swapped))
            for i, j in combinations(b.WIRE, 2):
                for delta in (1, 3):
                    same = i//(3*delta) == j//(3*delta)
                    v = b.compare(w[i], w[j], delta)
                    self.assertEqual(b.drop(v, z), 2+same)
            def response(u):
                left = [0]*13
                out = []
                for v in u:
                    y, left = push([v[i] for i in w], left)
                    out.append(7-y)
                return out
            self.assertEqual(b.reconstruct(response), ('Carry', z, True, 21))
        self.assertEqual(b.synthetic(3), [['Carry', 21, 6], ['Drop', 21, 6], ['Flat', 5, 1],
                                          ['Flip', 5, 1], ['Tap', 5, 52]])

    def test_ternary(self):
        x = [2]*9+[3]*12+[0]*6
        y = x[:]
        y[6], y[15] = y[15], y[6]
        z = [0, 0, 2, 0, 3, 2, 0, 3, 2]+[0, 3, 2, 3, 3, 2, 3, 3, 2]*2
        self.assertEqual(sorted(z), sorted(x))
        self.assertEqual([b.drop(v, b.tree(b.WIRE)) for v in (x, y, z)], [2, 1, 0])
        self.assertEqual(push(z, [0]*13), (0, [2]*13))
        self.assertEqual(push(x, [0]*13), (2, [0]*13))
        self.assertEqual(b.drop([3]*27, b.tree(b.WIRE)), 3)
        row = [2]+[3]*26
        self.assertEqual(b.meter('Carry', b.tree(b.WIRE), 0, [row]*2), [2, 3])
        self.assertEqual(b.meter('Drop', b.tree(b.WIRE), 0, [row]*2), [2, 2])
        self.assertEqual(b.meter('Tap', 9, 0, [row]*2), [3, 3])

    def test_counts(self):
        info = b.information()
        self.assertEqual(b.N, 833712928048000000)
        self.assertEqual(info['adaptive_frames_lower'], 52)
        self.assertEqual(info['middle'], '9/28')
        self.assertEqual(info['rare'], '59049/743642900')
        self.assertAlmostEqual(info['fixed_success_upper'][56], 0.0908764255924383)
        self.assertEqual(info['prices'][24]['actions'], 912)
        self.assertEqual(len(b.pack([[0]*27]*4)), 36)
        self.assertEqual(b.pack([[7]*27])[-1], 9*512-1)
        with self.assertRaises(AssertionError):
            b.pack([[8]*27])
        rows = b.iid_rows()
        for v in rows.values():
            self.assertEqual(v['total'], 8**27)
        self.assertEqual(rows['Drop']['arbitrary'], 948744195897146753662333)
        self.assertEqual(rows['Tap']['arbitrary'], rows['Tap']['allowed'])
        self.assertLess(rows['Drop']['arbitrary'], rows['Drop']['allowed'])


if __name__ == '__main__':
    unittest.main()
