"""Standalone structural tests. No evaluation groups or solver outputs are read."""
from copy import deepcopy
from itertools import combinations, permutations, product
from math import factorial
from random import Random
import unittest

if __package__:
    from . import design
    from . import equivalence as eq
else:
    import design
    import equivalence as eq

ZERO = [0]*8
RICH = list(range(8))
BASE = [[i,i+1,0] for i in range(0,8,2)]


def literal(rule,reverse,waves):
    """Scalar, simultaneous formation, independent of truth-table logic."""
    old = [False]*4
    for row in waves:
        current = list(row)
        for stage in rule:
            source = current
            current = [None]*8
            for slot,(i,j,d) in enumerate(stage):
                p,q = source[i],source[j]
                switch = old[slot] if d else p>q
                if d:
                    old[slot] = p>q
                current[i],current[j] = (q,p) if switch else (p,q)
    return [7-x if reverse else x for x in current]


def trial(rng,n=4):
    graph = []
    for r in range(n):
        order = rng.sample(RICH,8)
        graph.append([[u,v,rng.randrange(2) if r==n-1 else 0] for u,v in zip(order[::2],order[1::2])])
    return graph


def reverse_first(lag):
    graph = [deepcopy(BASE) for _ in range(4)]
    graph[-1][:2] = [[1,0,lag],[2,3,lag]]
    return graph


def coupled():
    first = [deepcopy(BASE) for _ in range(4)]
    first[-1][:2] = [[0,2,1],[1,3,1]]
    second = [deepcopy(BASE) for _ in range(4)]
    second[-1][:2] = [[0,3,1],[2,1,1]]
    return first,second


def small_oracle(a,b,ties,opposite=False):
    # Exhaust every assignment of four active lanes. The other four have
    # identical uncoupled actions. Group priors by their predictions on a
    # distinct current, which reveals the complete switch selection.
    values = list(product(range(8),repeat=4)) if ties else list(permutations(range(4)))
    waves = [list(x)+[4,5,6,7] for x in values]
    classes = {}
    for p in waves:
        u = tuple(literal(a,0,[p,RICH])+literal(b,0,[p,RICH]))
        if u not in classes:
            classes[u] = [p,0]
        classes[u][1] += 1
    if opposite:
        # For complementary outputs, the two remaining reversed pairs
        # must sum to seven. This has probability 1/64 or 1/(7*5).
        # In a distinct assignment the first four then contain two
        # complementary pairs. In relative ranks they must sum to three.
        def agrees(p,v):
            x,y = literal(a,0,[p,v])[:4],literal(b,0,[p,v])[:4]
            return all(a+b==(7 if ties else 3) for a,b in zip(x,y))
        good = sum(n*sum(agrees(p,v) for v in waves) for p,n in classes.values())
        total = len(waves)**2*(64 if ties else 35)
        return total-good,total
    errors = sum(n*sum(literal(a,0,[p,v])!=literal(b,0,[p,v]) for v in waves)
                 for p,n in classes.values())
    return errors,len(waves)**2


class Proof(unittest.TestCase):
    def test_dormant(self):
        direct = [BASE]
        dead = [deepcopy(BASE) for _ in range(4)]
        dead[-1][0][-1] = dead[-1][1][-1] = 1
        self.assertTrue(eq.equivalent(direct,dead))
        self.assertEqual(eq.difference(direct,dead),None)
        self.assertEqual(eq.disagreement(direct,dead),(0,factorial(8)**2))
        for stage in dead:
            stage.reverse()
        self.assertTrue(eq.equivalent(direct,dead))

    def test_ties_needed(self):
        direct,delayed = reverse_first(0),reverse_first(1)
        self.assertFalse(eq.equivalent(direct,delayed))
        self.assertIsNone(eq.permutation_difference(direct,delayed))
        self.assertEqual(eq.disagreement(direct,delayed)[0],0)
        x,y = eq.disagreement(direct,delayed,ties=True)
        self.assertEqual(x*64,y*7)
        x,y = eq.disagreement([BASE],delayed,ties=True)
        self.assertEqual(x*64,y*49)
        past,now = eq.difference(direct,delayed,rich=True)
        self.assertEqual(past,ZERO)
        self.assertEqual(sorted(now),RICH)
        self.assertNotEqual(literal(direct,0,[past,now]),literal(delayed,0,[past,now]))

    def test_binary_witness_and_memory_horizon(self):
        rng = Random(73628861)
        for t in range(20):
            a,b = trial(rng,t%4+1),trial(rng)
            for _ in range(12):
                q = [[rng.randrange(8) for _ in RICH] for _ in range(4)]
                for flip in (0,1):
                    self.assertEqual(literal(a,flip,q),eq.predict(a,flip,q))
                    self.assertEqual(literal(a,flip,q),literal(a,flip,q[-2:]))
            test = eq.difference(a,b)
            if test is not None:
                self.assertLessEqual(set(sum(test,[])),{0,1})
                self.assertNotEqual(literal(a,0,test),literal(b,0,test))
            rich = eq.permutation_difference(a,b)
            count,size = eq.disagreement(a,b)
            self.assertEqual(size,factorial(8)**2)
            self.assertEqual(count==0,rich is None)
            if rich:
                self.assertEqual(list(map(sorted,rich)),[RICH,RICH])
                self.assertNotEqual(literal(a,0,rich),literal(b,0,rich))
            self.assertEqual(eq.difference(a,b,0,1),[ZERO,ZERO])

    def test_four_lane_exhaustion(self):
        a,b = coupled()
        for c in (b,[BASE],reverse_first(1)):
            for ties in (False,True):
                x,n = small_oracle(a,c,ties)
                y,t = eq.disagreement(a,c,ties=ties)
                self.assertEqual(x*t,y*n)
                self.assertEqual(t,(8**8 if ties else factorial(8))**2)

    def test_opposite_heads(self):
        before = [BASE]
        after = [[[j,i,0] for i,j,d in BASE]]
        for ties in (False,True):
            size = 8**8 if ties else factorial(8)
            equal = 8**4 if ties else factorial(4)*2**4
            self.assertEqual(eq.disagreement(before,before,0,1,ties),(size**2,size**2))
            self.assertEqual(eq.disagreement(before,after,0,1,ties),((size-equal)*size,size**2))
        a,b = coupled()
        b[-1][2:] = [[5,4,0],[7,6,0]]
        for ties in (False,True):
            x,n = small_oracle(a,b,ties,opposite=True)
            y,t = eq.disagreement(a,b,0,1,ties)
            self.assertEqual(x*t,y*n)
        witness = eq.permutation_difference(before,after,1,0)
        self.assertNotEqual(literal(before,1,witness),literal(after,0,witness))

    def test_complete_cover(self):
        chains = list(design.chains())
        self.assertEqual(len(chains),70)
        self.assertTrue(all(sorted(wave)==RICH for wave in chains))
        self.assertEqual({m for q in chains for m in eq.thresholds(q)},set(range(1,255)))
        rows = list(design.reference())
        self.assertEqual(len(rows),141)
        opening = [rows[0]]+rows[1:15:2]
        self.assertEqual(design.paired(opening,rows[16]),rows[2:17:2])
        a,b = coupled()
        rng = Random(610729)
        for graph in (a,b,trial(rng)):
            static = deepcopy(graph)
            for e in static[-1]:
                e[2] = 0
            for wave in chains:
                self.assertEqual(literal(graph,0,[wave,wave]),literal(static,0,[wave,wave]))

    def test_weighted_design(self):
        a,b = coupled()
        keys = [eq.signature(g) for g in (a,b,[BASE])]
        w = [3,1,2]
        def active(p):
            return tuple(eq.switched(k,p) for k in keys)
        expected = {active(list(p)+[0]*4) for p in product(range(4),repeat=4)}
        reps = list(design.all_priors(keys))
        self.assertEqual(expected,{active(p) for p in reps})
        def score(p,x):
            values = [literal(g,0,[p,x]) for g in (a,b,[BASE])]
            return sum(w[i]*w[j]*sum(abs(v-u) for v,u in zip(values[i],values[j]))
                       for i,j in combinations(range(3),2))
        query,value = design.maximize(keys,w,reps)
        self.assertEqual(value,score(*query))
        # Only four active lanes, but their priority spacing can be arbitrary.
        self.assertEqual(value,max(score(p,list(x)+[0]*4) for p in reps for x in permutations(RICH,4)))
        self.assertGreater(design.maximize(keys,w)[1],0)
        self.assertEqual(design.maximize([keys[0]]*2)[1],0)
        self.assertEqual(design.medoid(keys[:2],[3,1]),(0,eq.risk(*keys[:2])[0],4*factorial(8)**2))

    def test_rare_twins(self):
        rng = Random(391605)
        calls = [[ZERO,ZERO]]+[[a,a] for a in list(design.chains())[:7]]
        calls += [[rng.sample(RICH,8),rng.sample(RICH,8)] for _ in range(24)]
        exposed = [0]*32
        for high in combinations(RICH,4):
            a,b = design.rare_twin(high)
            mask = sum(1<<i for i in high)
            events = [q for u,v,q in eq.signature(b)[1] if q]
            self.assertEqual(events,[1<<mask]*2)
            x,y = eq.disagreement(a,b)
            self.assertEqual(x*2450,y*69)
            query = [ZERO,eq.refine(mask)]
            self.assertNotEqual(literal(a,0,query),literal(b,0,query))
            for i,q in enumerate(calls):
                if literal(a,0,q)!=literal(b,0,q):
                    exposed[i] += 1
        self.assertEqual(sum(exposed[:8]),0)
        self.assertLessEqual(max(exposed),2)
        self.assertLessEqual(sum(exposed[:16]),16)
        self.assertLessEqual(sum(exposed),48)

    def test_shape(self):
        bad = deepcopy(BASE)
        bad[0][0] = 2
        for rule in ([],[bad],[BASE[:3]],[[[0,1,1],*BASE[1:]],BASE]):
            with self.assertRaises(ValueError):
                eq.signature(rule)
        with self.assertRaises(ValueError):
            eq.predict([BASE],0,[ZERO,[9]*8])


if __name__=="__main__":
    unittest.main()
