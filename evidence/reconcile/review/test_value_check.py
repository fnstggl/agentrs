from itertools import product
import math
import unittest
if __package__:
    from . import value_check as c
else:
    import value_check as c


class ValueReview(unittest.TestCase):
    def test_matched(self):
        offers = [dict(id=c.m.MOVES.index(pair)) for pair in ((0,1,1),(0,2,1),(1,3,1))]
        scores = [[0,9,9],[0,6,6],[0,5,5]]
        chosen,total = c.exhaustive(offers,scores)
        first,gain = c.exhaustive(offers,scores,True)
        self.assertEqual((total,gain),(11,9))
        self.assertEqual(first,[[offers[0]['id'],1]])
        self.assertEqual(chosen,[[p['id'],1] for p in offers[1:]])
        self.assertEqual(c.exhaustive([],[]),([],0.))

    def test_reverse(self):
        row = dict(id=1,law='direct',flags=1,odds=0.,conflict=1.)
        same = dict(row,net=[0,2]+[0]*31,shifted=[0,-2]+[0]*31)
        different = dict(same,law='range',flags=2)
        for arm,mass in [('live',1.125),('single',2.),('shifted',1.125)]:
            y = c.forecasts([same,different],[row],arm)
            back = c.forecasts([same,different],[row],arm,True)
            self.assertAlmostEqual(y[0][1],2*mass/(20+mass)/480*(-1 if arm=='shifted' else 1))
            self.assertEqual(y,back)

    def test_zero_share(self):
        # Integer approximation at zero used by the forced trial vector
        # agrees with the exact likelihood threshold for every count vector.
        for counts in c.m.COUNTS.values():
            for match in product(range(10),repeat=4):
                if sum(match)>9:
                    continue
                rounded = sum(a*round(400*math.log1p(24/n)) for a,n in zip(match,counts))
                yes = (2**9)*math.prod((n+24)**a for a,n in zip(match,counts))
                no = (5**9)*math.prod(n**a for a,n in zip(match,counts))
                self.assertEqual(rounded>=round(3600*math.log(2.5)),yes>=no)


if __name__=='__main__':
    unittest.main()
