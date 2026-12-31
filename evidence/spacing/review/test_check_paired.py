"""Synthetic width replay and adversarial input checks."""
from fractions import Fraction
import unittest
if __package__:
    from . import check_paired as p
else:
    import check_paired as p


class TestPaired(unittest.TestCase):
    def test_early_termination(self):
        lines=[[1],[0,0,0],[7,2],[0]*47,[1]*48,[17,4,5,14,28,35]]
        for law in p.w.KINDS:
            edges=list(range(9))*2
            raw=p.w.assemble(law,edges)
            self.assertEqual(p.simulate(raw,lines),
                             [n+64*b+4096*j for n,b,j in p.w.execute(raw,lines)])

    def test_threshold(self):
        for delta in (-2,-1,0,1):
            coef=[Fraction(21,2)+Fraction(delta,10**9),0,0]
            self.assertEqual(p.predict([(1,0,0)],coef,-1),[-10 if delta<-1 else -11])

    def test_distances_and_mass(self):
        design=[(1,0,0),(1,1,0),(9,3,2),(9,4,3)]
        self.assertEqual(p.distances({(2,4):2,(3,3):3,(4,4):1},design),(1,-5))
        bad=['Touch',[0]*18]
        with self.assertRaises(ValueError):
            p.legal(bad)

    def test_ties(self):
        self.assertEqual(p.order([[2,3,4,5,6],[4,5,6,7,8]]),([0,1,2,3],[0,1,2,3]))
        seq=[[-208,-209,-211,-208],[-219,-206,-203,-211],[-216,-194,-211,-211],
             [-206,-202,-208,-200],[-216,-203,-198,-214]]
        observed,exact=p.order(seq)
        self.assertEqual(exact,[0,1,2,3])
        self.assertEqual(set(observed),set(exact))


if __name__=='__main__':
    unittest.main()
