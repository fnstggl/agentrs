"""A frozen current line cannot satisfy either changed specification."""
import unittest
from .records import FIRST
from .port import check,OPEN,price


class Scope(unittest.TestCase):
    def test_smallest_witness(self):
        from .host import marks
        s=list(range(9))
        def f(k,w):
            return marks(k,s,0,w)[-1]
        for k in ('Sequence','Concurrent'):
            self.assertEqual(f(k,[1,16,256]),1)
            self.assertEqual(f(k,[0,16,256]),0)
            self.assertEqual(f(k,[1,16,64,256]),0)
            self.assertEqual(f(k,[1,16,320]),1)
        self.assertEqual(f('Concurrent',[17,256]),1)
        self.assertEqual(f('Sequence',[17,256]),0)
        self.assertEqual(f('Sequence',[1,16,4,256]),1)
        self.assertEqual(f('Concurrent',[1,16,4,256]),0)

    def test_invalid(self):
        self.assertEqual(price(16)['actions'],416)
        for v in (True,-1,4096):
            with self.assertRaises(ValueError):
                check([OPEN[0],OPEN[1],[v]*8],[[0]*8]*3)
