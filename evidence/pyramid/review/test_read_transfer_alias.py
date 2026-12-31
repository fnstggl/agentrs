"""Exact synthetic count checks without new observations."""
import unittest
if __package__:
    from . import read_transfer_alias as a
else:
    import read_transfer_alias as a


class Conditional(unittest.TestCase):
    def test_partitions(self):
        alternatives = list(a.partitions(range(9)))
        self.assertEqual(len({tuple(sorted(tuple(sorted(w[j:j+3])) for j in (0,3,6)))
                              for w in alternatives}), 280)

    def test_uninformative(self):
        s = dict(kind='carry', order=a.rd.W)
        x = [[[3]*27]*4]*6
        y = a.rd.predicted(s, x)
        self.assertEqual(a.support(x, y, s), {0: 280**3})
        self.assertEqual(a.swapped(x, y, s)[0], {0: 81})

    def test_pair(self):
        # In an equipartition of the first nine, wires 0 and 1 share a triple
        # with probability 2/8. Moving either to one of six other places breaks it.
        x = [[a.compare(0, 1, 1)]+[[3]*27]*3]*6
        for kind in ('drop', 'carry'):
            s = dict(kind=kind, order=a.rd.W)
            y = a.rd.predicted(s, x)
            self.assertEqual(a.support(x, y, s)[0], 280**3//4)
            self.assertEqual(a.swapped(x, y, s)[0][0], 81-12)


if __name__ == '__main__':
    unittest.main()
