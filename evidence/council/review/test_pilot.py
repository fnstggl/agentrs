"""Synthetic falsification checks for the arbitration reader."""
from fractions import Fraction
import itertools
from random import Random
import unittest

if __package__:
    from . import pilot_source as s,pilot_orders as orders,pilot_aliases as aliases,pilot_vm
else:
    import pilot_source as s,pilot_orders as orders,pilot_aliases as aliases,pilot_vm


def random_ranks(r):
    return (0,*r.sample(range(1,25),24))


def direct(w,allow,v,swap=None):
    def better(i,j):
        answer = 2*sum(order[i]>order[j] for order in v)>len(v)
        return answer ^ (swap==tuple(sorted((i,j))))
    leader = prev = w[0]
    out = []
    for item in w[1:]:
        hit = item!=leader and (better(item,leader) or allow and better(item,prev))
        out.append(hit)
        if hit:
            leader = item
        prev = item
    return bytes(out)


class Arithmetic(unittest.TestCase):
    def test_sensor(self):
        y = [1,1,0,1,0,0,1]
        z = [1,1,1,1,1,0,1]
        sums = [Fraction(0)]*3
        for lo,hi,flip in itertools.product((3,8,15),(85,92,97),(0,1)):
            prob = [Fraction(lo,100),Fraction(hi,100)]
            if flip:
                prob = [1-a for a in prob]
            likelihood = Fraction(1)
            for a,b in zip(z,y):
                likelihood *= prob[a] if b else 1-prob[a]
            for i,t in enumerate([*prob,1]):
                sums[i] += likelihood*t
        self.assertEqual(s.calibration(z,y),tuple(v/sums[2] for v in sums[:2]))
        self.assertEqual(s.quality((Fraction(0),Fraction(1)),bytes(3072),bytes(3072)),
                         dict(q=1,full=1,subset=1,inverse=0))

    def test_comparisons(self):
        gen = Random(823)
        for appeal,count in itertools.product((False,True),(1,3)):
            v = tuple(random_ranks(gen) for _ in range(count))
            w = [[gen.randrange(25) for _ in range(9)] for _ in range(6)]
            evidence = orders.Incidence(appeal,v)
            prior = s.signals(w,appeal,v,evidence)
            self.assertEqual(prior,b''.join(direct(row,appeal,v) for row in w))
            pivots = {e for e in s.PAIRS if prior!=b''.join(direct(row,appeal,v,e) for row in w)}
            self.assertEqual(pivots,evidence.pivots)

    def test_witness(self):
        v = (s.ROLES,)
        alt = (s.ROLES,s.ROLES,(0,*range(24,0,-1)))
        self.assertEqual(s.differences((False,alt),(False,v)),(0,False))
        self.assertEqual(s.differences((False,alt),(True,v)),(0,True))
        order = (0,2,1,*range(3,25))
        self.assertEqual(s.differences((True,v),(True,(order,))),(1,True))
        self.assertEqual(s.signals([[6,0,4,4]],True,v),bytes([0,1,0]))
        self.assertEqual(s.signals([[6,0,4,4]],False,v),bytes([0,0,0]))
        self.assertEqual(s.signals([[6,3,6]],True,v),bytes([0,0]))

    def test_reversals(self):
        gen = Random(513)
        for active in (False,True):
            v = tuple(random_ranks(gen) for _ in range(3))
            x = [[gen.randrange(25) for _ in range(9)] for _ in range(9)]
            targets = [[gen.randrange(1,25) for _ in range(25)] for _ in range(48)]
            counters = orders.Incidence(active,v)
            paid = s.signals(x,active,v,counters)
            choices = aliases.movable(v)
            hidden = aliases.matching(choices.keys()-counters.pivots)
            edges = aliases.visible(targets,active,v,hidden)[:6]
            self.assertGreater(len(edges),1)
            outcomes = set()
            for selectors in itertools.product((False,True),repeat=len(edges)):
                flips = [e for e,t in zip(edges,selectors) if t]
                changed = aliases.swap(v,choices,flips)
                self.assertEqual(s.signals(x,active,changed),paid)
                outcomes.add(s.signals(targets,active,changed))
            self.assertEqual(len(outcomes),2**len(edges))

    def test_integer_reader(self):
        from lab.council import build
        gen = Random(842)
        v = tuple(random_ranks(gen) for _ in range(3))
        for edit in ('intact','sham','vote','history'):
            graph = build(True,list(map(list,v)),edit)
            actual = v if edit=='intact' or edit=='history' else v[::-1] if edit=='sham' else (v[0],)*3
            proof = pilot_vm.prove(graph.dump(),edit!='history',actual,edit)
            self.assertEqual(proof['transitions'],15650)
        raw = build(True,list(map(list,v))).dump()
        with self.assertRaises(ValueError):
            pilot_vm.prove(raw,False,v)
        with self.assertRaises(ValueError):
            pilot_vm.prove(raw,True,v[::-1])

    def test_boundaries(self):
        for wrong in [(s.ROLES,)*2,[(0,)*25],[(1,0,*range(2,25))],[(False,*range(1,25))]]:
            with self.assertRaises(ValueError):
                s.ranks(wrong)
        with self.assertRaises(ValueError):
            s.word_format([[25]*9],9)
        self.assertEqual(s.sample(Random(11),6), Random(11).sample(range(1,25),6))
        self.assertEqual(s.sample(Random(11),24),Random(11).sample(range(1,25),24))
        self.assertEqual(orders.tariff(16)['actions'],176)
        self.assertTrue(orders.eligible(dict(cpu=5,kib=524288),5))
        self.assertFalse(orders.eligible(dict(cpu=5,kib=524289),5))


if __name__=='__main__':
    unittest.main()
