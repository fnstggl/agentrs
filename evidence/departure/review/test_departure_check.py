"""Falsification fixtures for the timing and coverage checks."""
from itertools import combinations,product
import unittest
import numpy as np
from lab.departure import build
if __package__:
    from . import departure_math as d
else:
    import departure_math as d


class Probes(unittest.TestCase):
    def test_all_handoffs(self):
        bank = [d.BASE]+[['block',d.ID,list(b)] for b in combinations(range(11),4)]
        rank = d.departures(bank,d.rank_lots()).reshape(len(bank),12,3)
        for i in range(12):
            self.assertTrue((rank[:,i]==np.array([6,12,24-i])+72*(i%2)).all())
        lots = [[d.pulse(0,h+1),d.pulse(0),d.pulse(0,h)] for h in range(11)]
        y = d.departures(bank,lots)
        self.assertTrue((y[:,:,:2]==6).all())
        for i,(_,_,mask) in enumerate(bank):
            self.assertEqual(np.flatnonzero(y[i,:,2]==12).tolist(),mask)
        self.assertEqual(len(set(map(tuple,y[:,:10,2]))),331)
        self.assertLess(len(set(map(tuple,y[:,:8,2]))),331)

    def test_fork(self):
        bank = [['join',[i+4*(s^b) for s in (0,1) for i,b in enumerate(mask)]+[8,9,10,11],[]]
                for mask in product((0,1),repeat=4)]
        rank = d.departures(bank,d.rank_lots()).reshape(len(bank),12,3)
        for i in range(12):
            tail = 8-i%4 if i<8 else 12-i
            self.assertTrue((rank[:,i]==np.array([6,12,12+tail])+72*(i%2)).all())
        outcomes = d.departures(bank,[[d.pulse(72,0,j) for j in (1,2,3)]])[:,0]
        self.assertTrue(np.array_equal(outcomes,outcomes[::-1]))
        self.assertEqual(len(set(map(tuple,outcomes))),8)

    def test_clock(self):
        lots = [[[g]+[v]*12 for _ in range(8)] for g,v in product((0,72),(0,6))]
        lots.extend(d.draw(9390321,3,8))
        for spec,_ in d.devices(904123).values():
            vm = build(spec)
            for expected,lot in zip(d.departures([spec],lots)[0],lots):
                packed = []
                for row in lot:
                    packed.append(row[0])
                    packed.extend(a+7*b for a,b in zip(row[1::2],row[2::2]))
                self.assertEqual(vm.run(packed)[6::7],expected.tolist())

    def test_tamper(self):
        x = d.OPEN+d.rank_lots()
        y = d.departures([d.BASE],x)[0]
        y[3,2] += 1
        with self.assertRaises(ValueError):
            d.universe(y)
        with self.assertRaises(ValueError):
            d.departures([d.BASE],[[d.pulse(73,0)]])


if __name__=='__main__':
    unittest.main()
