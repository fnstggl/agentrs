"""Exact noise-free checks. No experiment, host or competitor imports."""
from copy import deepcopy
from hashlib import sha256
from itertools import combinations, permutations, product
import json
import unittest

if __package__:
    from .thermal_inverse import initial, recover, solve
    from .thermal_fixtures import fixture, shared_rows, simulate
else:
    from thermal_inverse import initial, recover, solve
    from thermal_fixtures import fixture, shared_rows, simulate


def exhaustive(graph,weights,rows,slots):
    """All legal assignments on two unfixed zones, scored by full forward replay."""
    def choices(i):
        return [[p,q,d] for p,q in permutations([j for j in range(8) if j!=i],2)
                for d in (0,1)]
    kept = []
    for edits in product(*(choices(i) for i in slots)):
        model = graph.copy()
        for i,e in zip(slots,edits):
            model[i] = e
        if sum(e[2] for e in model) not in (0,3):
            continue
        if all(simulate(model,tape,weights,y[0])==y for tape,y in rows):
            kept.append(model)
    return sorted(kept)


def pair_panel(delay):
    w = [1,1,2,2,3,3,4,4]
    graph = [[(i+4)%8,(i+2)%8,int(delay and i in (0,2,4))] for i in range(8)]
    _,_,rows = fixture(726)
    probes = [(i,j) for i,j in combinations(range(8),2) if w[i]!=w[j]]
    for row,(i,j) in zip(rows[1:],probes):
        row[0][0] = [int(k==i)-int(k==j) for k in range(8)]
    for tape,y in rows:
        y[:] = simulate(graph,tape,w,6)
    return w,rows


def all_from_pairs(w,rows):
    # Independent global oracle on the controlled opposite-pulse fixture.
    # Four incidence patterns give four different aggregate shifts.
    adjacency = {}
    for x,y in rows[1:25]:
        i,j = x[0].index(1),x[0].index(-1)
        delta = y[2]-y[0]-2*sum(a*b for a,b in zip(w,x[1]))-(w[i]-w[j])
        [(u,v)] = [(u,v) for u,v in product((0,1),repeat=2) if w[j]*v-w[i]*u==delta]
        adjacency[i,j],adjacency[j,i] = u,v

    def links(i):
        for p,q in permutations([j for j in range(8) if j!=i],2):
            for d in (0,1):
                if all((q==j or (not d and p==j))==adjacency[i,j]
                       for j in range(8) if w[i]!=w[j]):
                    yield [p,q,d]
    valid,attempted = [],0
    for graph in product(*(links(i) for i in range(8))):
        if sum(d for p,q,d in graph) not in (0,3):
            continue
        attempted += 1
        if all(simulate(graph,x,w,y[0])==y for x,y in rows[1:]+rows[:1]):
            valid.append(list(graph))
    return sorted(valid),attempted


class Thermal(unittest.TestCase):
    def test_unrestricted_global_oracle(self):
        for delay in (0,1):
            w,rows = pair_panel(delay)
            enumerated,total = all_from_pairs(w,rows)
            self.assertEqual(total,7168 if delay else 256)
            bank,m = recover(rows,w)
            self.assertTrue(m['complete'])
            self.assertEqual(bank,enumerated)
            self.assertEqual(len(bank),1)

    def test_exact(self):
        for delay in (0,1):
            graph,w,rows = fixture(0,delay)
            for n in (16,32):
                found,m = solve(rows[:n],w)
                self.assertEqual(found,graph)
                self.assertEqual((m['lag_rows'],m['count'],m['complete']),(n-1,1,1))
                self.assertEqual(m['zone_proposals'],392)
                self.assertEqual(m['lag_values'],392*(n-1))
                self.assertLessEqual(m['compatible'],m['legal'])
                self.assertLessEqual(m['legal'],m['hits'])
                self.assertLessEqual(m['hits'],m['visits'])
                self.assertLessEqual(m['solutions'],m['attempted'])
                self.assertLessEqual(m['attempted'],m['refinements'])

    def test_support(self):
        for delay in (0,1):
            target,w,rows = shared_rows(delay)
            bank,m = recover(rows,w)
            self.assertEqual(m['complete'],1)
            self.assertEqual(bank,exhaustive(target,w,rows,(2,4)))
            self.assertEqual(len(bank),2)
            self.assertEqual(bank,sorted(bank))
            code = json.dumps(bank,separators=(',',':')).encode()
            self.assertEqual(sha256(code).hexdigest(),m['support'])
            chosen,stats = solve(list(reversed(rows)),w)
            self.assertEqual(chosen,bank[0])
            self.assertEqual(stats['support'],m['support'])
            self.assertEqual(stats['design_steps'],2048)

    def test_late_onset(self):
        target,w,rows = fixture(91,True)
        for j,(tape,y) in enumerate(rows[1:]):
            for i in range(1+j%6):
                tape[i] = [0]*8
            y[:] = simulate(target,tape,w,6)
        rows[0][1][:] = simulate(target,rows[0][0],w,6)
        bank,m = recover(rows,w)
        self.assertEqual(m['complete'],1)
        self.assertIn(target,bank)
        for g in bank:
            self.assertTrue(all(simulate(g,x,w,6)==y for x,y in rows))

    def test_incompatible(self):
        _,w,rows = fixture(0)
        rows[-1][1][1] += 1
        bank,m = recover(rows,w)
        self.assertEqual((bank,m['complete'],m['count']),([],1,0))

    def test_shortcut_and_caps(self):
        _,w,rows = shared_rows(0)
        bank,m = recover(rows,w,capacity=1)
        self.assertEqual((len(bank),m['stopped'],m['complete']),(1,3,0))
        bank,m = recover(rows,w,limit=0)
        self.assertEqual((bank,m['stopped'],m['complete']),([],1,0))
        bank,m = recover(rows[:1],w)
        self.assertEqual((bank,m['old_match'],m['complete']),([initial()],1,0))

    def test_types(self):
        _,w,rows = fixture(0)
        for b in ([],[rows[0]]*33,[[[],[]]],[[]]):
            with self.assertRaises(ValueError):
                recover(b,w)
        for bad in (True,-2,2,1.0):
            copy = deepcopy(rows)
            copy[1][0][1][2] = bad
            with self.assertRaises(ValueError):
                recover(copy,w)
        rows[0][1][0] += 1
        with self.assertRaises(ValueError):
            recover(rows,w)
        with self.assertRaises(ValueError):
            recover(rows,[1]*8)
        with self.assertRaises(ValueError):
            recover(rows,w,capacity=0)


if __name__=='__main__':
    unittest.main()
