"""Independent worksheet fixtures. No exposed group, solver, goal or label reuse."""
from itertools import permutations
from random import Random
import unittest
import numpy as np
if __package__:
    from . import reach as r
else:
    import reach as r


def sample(rng, law):
    return (law, rng.sample(list(permutations(range(8), 2)), 7),
            rng.sample(range(8), 8))


def reply(tree, book, flip=False):
    law, pairs, leaves = tree
    out, old = [], [0]*8
    for row in book:
        node = 0
        if law == 'simple':
            node = 7
        else:
            while node < 7:
                a,b = pairs[node]
                selected = row[b] if law == 'current' else old[b]
                node = 2*node + (1 if row[a] < selected else 2)
        value = row[leaves[node-7]]
        out.append(3-value if flip else value)
        for i,v in enumerate(row):
            if v:
                old[i] = v
    return tuple(out)


def sparse(law='current'):
    pairs = [(0,1),(1,2),(4,5),(2,3),(1,0),(5,6),(6,7)]
    return [(law, pairs, [0,2,1,3,4,5,6,7]),
            (law, pairs, [1,2,0,3,4,5,6,7])]


class Constructive(unittest.TestCase):
    def test_force(self):
        for i in range(8):
            q = r.force(i)
            self.assertTrue(all(row.count(row[i]) == 1 for row in q))
            for a,b in permutations(range(8), 2):
                self.assertEqual({row[a]<row[b] for row in q}, {False, True})

    def test_probes(self):
        rng = Random(910741)
        for law in ('current','history','simple'):
            for rep in range(16):
                tree = sample(rng,law) if law != 'simple' else ('simple',[],[rep % 8])
                rows, _ = r.stream(lambda q:reply(tree,q,rep % 2), None, n=5)
                x = np.array([q for q,y in rows])
                y = np.array([y for q,y in rows])
                if rep % 2:
                    y = 3-y
                front = y[2]+3*y[3]
                self.assertEqual(front[0] != front[2], law == 'history')
                if law == 'history':
                    self.assertEqual((front[0],front[2]), (tree[2][7],tree[2][0]))
                self.assertEqual(r.simple(x,y), rep % 8 if law == 'simple' else None)
                if law != 'simple':
                    p = r.predictions(r.tables([tree]),x.reshape(-1,8),r.references(x).reshape(-1,8))
                    self.assertTrue(np.array_equal(p.reshape(5,8),y))

    def test_certificate(self):
        rng = Random(94131)
        for k in range(48):
            left = sample(rng, ('current','history')[k % 2])
            right = sample(rng, ('current','history')[(k // 2) % 2])
            probe = r.separate(left,right)
            self.assertIn(len(probe), (1,2))
            self.assertNotEqual(reply(left,probe),reply(right,probe))
            self.assertIsNone(r.separate(left,left))
            if left[0] == 'history':
                self.assertTrue(all(r.satisfy(edges) is not None for _,edges in r.paths(left)))

    def test_equivalent(self):
        # The first two predicates exclude the entire leftmost quarter.
        pairs = [(0,1),(1,0),(2,3),(3,4),(4,5),(5,6),(6,7)]
        a = ('current',pairs,list(range(8)))
        b = ('current',pairs,[1,0,2,3,4,5,6,7])
        self.assertIsNone(r.separate(a,b))
        self.assertIsNotNone(r.separate(('history',*a[1:]),('history',*b[1:])))

    def test_sparse_bank(self):
        a,b = sparse()
        for law in ('current','history'):
            bank = sparse(law)
            x = np.array(r.OPEN*4)
            y = np.array([reply(bank[0],w) for w in x])
            book,work = r.next_sheet(x,y,bank)
            self.assertEqual(len(book),8)
            self.assertNotEqual(reply(bank[0],book),reply(bank[1],book))
            self.assertGreater(work['splits'][0][1],0)
            self.assertTrue(all(type(v) is int and v in range(4) for row in book for v in row))
        self.assertEqual(r.separate(a,b)[0][:4], (0,1,2,3))

    def test_purchase_boundary(self):
        rng = Random(991104)
        actual = sample(rng,'history')
        counts, issued, freeze = [], [], []
        def issue(book):
            self.assertEqual((len(book),len(book[0])), (8,8))
            issued.append(book)
            return reply(actual,book,True)
        def solver(x,y,limit):
            self.assertEqual(len(x),len(issued))
            self.assertEqual(len(y),len(issued))
            self.assertEqual(limit,128)
            counts.append(len(x))
            return [actual,actual], dict(complete=False)
        rows,actions = r.stream(issue,solver,lock=lambda hist:freeze.append(len(hist)))
        self.assertEqual(tuple(counts),r.STAGES)
        self.assertEqual(freeze,[16])
        self.assertEqual(len(actions),len(rows))
        self.assertEqual(len(issued),32)


if __name__ == '__main__':
    unittest.main()
