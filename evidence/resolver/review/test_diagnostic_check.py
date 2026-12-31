"""Falsifiable controls for the format follow-through tests."""
from fractions import Fraction
from itertools import product
import unittest
if __package__:
    from . import diagnostic_check as c
else:
    import diagnostic_check as c


class Check(unittest.TestCase):
    def test_miss(self):
        s=[(0,8,9),(1,8,9),(2,8,9)]
        missed=sum(all(j not in s[i] for j,i in enumerate(routes))
                   for routes in product(range(3),repeat=8))
        self.assertEqual(c.miss(s,range(8)),Fraction(missed,3**8))
        self.assertEqual(c.population_miss(),Fraction(975023,29524500))

    def test_schedule(self):
        x=c.schedule()
        self.assertEqual(c.tariff(x)['actions'],194)
        self.assertEqual(len(set(map(tuple,x[24:]))),8)
        for j in range(10):
            s=[{j,(j+1)%10,(j+2)%10}]*3
            for word in x[:24]:
                self.assertEqual(c.answer(s,'Choose',word,0),c.answer(s,'Revise',word,0))
            w=[2*j,2*j+1]
            for k,expected in [('Choose',0),('Revise',1)]:
                self.assertEqual(c.answer(s,k,w,0),expected)
                self.assertEqual(c.answer(s,k,w[::-1],0),1-expected)

    def test_floor(self):
        for a,b in product(range(0,7,2),repeat=2):
            err=min((x-a)**2+(x-b)**2 for x in range(7))
            self.assertEqual(err,2*c.joint_floor([a],[b]))

    def test_packet_tie_mask_and_raw(self):
        def graph(t,w):
            raw=c.vm.build(t,w)
            return dict(terms=t,w=w,raw=raw.decode(),sha=c.sha(raw))
        v=graph([[25,7],[9,14],[9,1023]],[30,30,60])
        self.assertEqual(c.packet(v),9)
        self.assertEqual(c.packet(graph([[9,1023]],[120])),255)
        v['terms'][0][1]=13
        with self.assertRaisesRegex(ValueError,'donor graph'):
            c.packet(v)


if __name__=='__main__':
    unittest.main()
