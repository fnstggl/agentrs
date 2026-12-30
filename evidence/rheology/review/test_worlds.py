"""Exact small singular populations and planted distortions of the posterior study."""
from copy import deepcopy
from fractions import Fraction
from itertools import combinations
from math import comb
import unittest
import numpy as np

if __package__:
    from . import worlds as w
else:
    import worlds as w


class SwitchTests(unittest.TestCase):
    def test_caps(self):
        # Eight distinct singleton signatures must each be occupied. One
        # has two interchangeable members. Equal measured mass forces all
        # eight gains to be equal, with 8 possible common values.
        eye = np.eye(8,dtype=int)
        x = np.column_stack([eye,eye[:,0]])
        groups,order = w.signatures(x,None,True)
        y = np.full(8,125)
        full,visits,stop = w.search(x,y,groups,9000)
        self.assertFalse(stop)
        self.assertEqual(full,[(tuple((g,j) for g in groups),2) for j in range(1,9)])
        self.assertEqual(([],1,True),w.search(x,y,groups,1))
        partial,_,stop = w.search(x,y,groups,9000,1)
        self.assertTrue(stop)
        self.assertEqual(partial,full[:1])
        # An exhausted inventory need not have room for another visit.
        self.assertEqual((full,visits,False),w.search(x,y,groups,visits))
        with self.assertRaisesRegex(ValueError,'complete inventory'):
            w.compare({'learned':([],False),'ordered':(full,False)},[(0,1)],{},'',
                      [[[[0,1]],0]])

    def test_sampling(self):
        # A 10-atom toy population has two profiles. List every assignment
        # explicitly using cut positions of an integer composition of 11.
        groups = (tuple(range(4)),tuple(range(4,10)))
        all_worlds = {}
        for active in combinations(range(10),8):
            for cuts in combinations(range(1,11),7):
                weights = np.diff((0,*cuts,11)).tolist()
                q = sum(v for i,v in zip(active,weights) if i<4)
                if q in (4,5):
                    all_worlds[tuple(zip(active,weights))] = q
        populations = []
        for q in (4,5):
            profile = ((groups[0],q),(groups[1],11-q))
            mass = sum(z==q for z in all_worlds.values())
            self.assertEqual(w.tails(w.sizes(profile))[8],mass)
            populations.append((profile,mass))
        draws = w.draws(populations,512,71803)
        self.assertTrue(all(z in all_worlds for z in draws))
        for law,q in all_worlds.items():
            parts,total = populations[q-4]
            prob = Fraction(total,len(all_worlds))
            left = 8
            for j,(ids,amount) in enumerate(parts):
                chosen = [v for i,v in law if i in ids]
                m = len(chosen)
                dims = w.sizes(parts[j:])
                count = w.capacities(*dims[0])[m]*w.tails(dims[1:])[left-m]
                prob *= Fraction(count,w.tails(dims)[left]*comb(len(ids),m))
                left -= m
                for value in chosen:
                    prob *= Fraction(w.assignments(m-1,amount-value),w.assignments(m,amount))
                    amount -= value
                    m -= 1
            self.assertEqual(prob,Fraction(1,len(all_worlds)))

    def test_failures(self):
        row,q = w.inputs()[0][0]
        w.deployment(row,q)
        faults = [
            ('cut selection',lambda v:v.update(target=None)),
            ('deployed graph',lambda v:v['caps']['32']['outputs'].update(
                learned=v['caps']['32']['outputs']['learned32'])),
            ('fresh score',lambda v:v['caps']['16']['score'].update(ordered=-1)),
            ('alias',lambda v:v['caps']['16']['aliases'].update(restore='learned')),
            ('arm membership',lambda v:v['caps']['32']['score'].pop('ordered32'))]
        for expected,corrupt in faults:
            bad = deepcopy(q)
            corrupt(bad)
            with self.assertRaisesRegex(ValueError,expected):
                w.deployment(row,bad)


if __name__=='__main__':
    unittest.main()
