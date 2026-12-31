"""Sensitivity of the branch and path checks to fabricated changes."""
from copy import deepcopy
import unittest
import numpy as np
if __package__:
    from . import late_check as a
else:
    import late_check as a

class Cases(unittest.TestCase):
    def test_clock(self):
        self.assertEqual(a.check_delay(375504),
                         dict(g=375504,clean=[29,4],displayed=[30,6]))
        self.assertEqual(a.check_delay(375507),
                         dict(g=375507,clean=[32,4],displayed=[32,4]))

    def test_conditional(self):
        # With an idle challenge between two different nonidle roles,
        # the second one must be admitted by an appeal.
        w=(2,0,3,0,2,0,3,0,2)
        z,occ=a.paths(w,(0,)*8,True)
        self.assertEqual(z,(4*26*4*274)**4)
        self.assertEqual(occ[1][2],z)
        self.assertEqual(occ[2][3],z)
        # If initial leader equals prior, a challenge is one fair trial.
        u=(2,3)+(0,)*7
        left=a.paths(u,(0,)*8,False)
        right=a.paths(u,(0,)*8,True)
        self.assertEqual(left,right)
        self.assertEqual(left[0],2*300*(4*274)**7)

    def test_flip(self):
        x = a.delayed(375505)
        y = a.s.noisy(375505,'Appeal',x)
        other = [[1-b for b in w] for w in y]
        self.assertTrue(np.array_equal(a.occupied(x,y),a.occupied(x,other)))

    def test_mutation(self):
        t = a.s.read(a.ROOT,'tapes-delay')[375504,'Leader']
        clone = a.s.read(a.ROOT,'quiet-delay')[375504,'Leader']
        h = a.histories(t,clone)
        self.assertEqual(h['invert'][1][:24],t['y'][:24])
        self.assertEqual(h['restore'],h['late'])
        self.assertEqual(h['replay'][1],2*t['y'][:16])
        bad = deepcopy(clone)
        bad['x'][18][-1] = 6
        with self.assertRaises(ValueError):
            a.histories(t,bad)
        bad = deepcopy(t)
        bad['y'][31][0]^=1
        bad['sha']=a.s.digest([bad['x'],bad['y']])
        with self.assertRaises(ValueError):
            a.orders.verify(bad)
        self.assertNotEqual(a.s.digest(h['late']),a.s.digest(h['invert']))

    def test_pricing(self):
        sample = a.s.read(a.ROOT,'late-delay')[375504,'Appeal']['blocks']['late']
        bill = sample['objective']['bill']
        names = sample['bank']['proposals']
        a.charges(bill,32,names,set())
        with self.assertRaises(ValueError):
            a.charges([bill[0]-32]+bill[1:],32,names,set())
        with self.assertRaises(ValueError):
            a.charges(bill,24,names,set())

    def test_stage_discrepancy(self):
        instances = a.s.read(a.ROOT,'late-delay')
        for i,g in enumerate(a.s.GROUPS):
            pair = [instances[g,k]['blocks'] for k in ('Leader','Appeal')]
            for block in ('early','mid','quiet','replay'):
                self.assertEqual(*(u[block]['bank'] for u in pair))
            for block in ('late','invert','restore'):
                l,r = [u[block]['bank']['trace'] for u in pair]
                self.assertEqual(l[0]['n'],28)
                self.assertEqual(l[0]==r[0],i>=4)
                self.assertEqual(l[1]['n'],32)
                self.assertNotEqual(l[1]['forecast'],r[1]['forecast'])
                self.assertNotEqual(l[1]['after'],r[1]['after'])
