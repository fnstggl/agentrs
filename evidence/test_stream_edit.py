"""Behavioral constraints independent of the parser-construction logic."""
from collections import deque
from itertools import permutations, product
import unittest
from lab.worlds.stream_edit import commissioning, device


def trace(m, word):
    s = 0
    y = [m['labels'][s]]
    for a in word:
        s = m['graph'][s][a]
        y.append(m['labels'][s])
    return y


def minimal(m):
    # Every reachable prefix needs a distinct residual output function iff
    # every pair of stored states has a distinguishing suffix.
    g, y = m['graph'], m['labels']
    seen = {0}
    q = deque([0])
    while q:
        for t in g[q.popleft()]:
            if t not in seen:
                q.append(t)
                seen.add(t)
    pairs = {(i,j) for i in seen for j in seen if y[i] != y[j]}
    while True:
        sep = pairs | {(i,j) for i in seen for j in seen
                       if any(a in pairs for a in zip(g[i],g[j]))}
        if len(sep) == len(pairs):
            return len(seen) == len(g) and len(sep) == len(g)*(len(g)-1)
        pairs = sep


def shape(m):
    # Quotient input permutations, reachable-state numbering and display names.
    def describe(order):
        modes = [0]
        colours = {}
        rows = []
        for s in modes:
            row = [colours.setdefault(m['labels'][s],len(colours))]
            for a in order:
                t = m['graph'][s][a]
                if t not in modes:
                    modes.append(t)
                row.append(modes.index(t))
            rows.append(tuple(row))
        return tuple(rows)
    return min(describe(o) for o in permutations(range(4)))


class Syntax(unittest.TestCase):
    def test_panel(self):
        kinds = ('keep','relabel','practice','escape','nest')
        shapes = {k:set() for k in kinds}
        for seed in range(128):
            words = commissioning(seed)
            self.assertEqual(len(set(words)),8)
            self.assertEqual(len({a for w in words for a in w}),3)
            self.assertTrue(all(len(w)==6 and isinstance(w,tuple) for w in words))
            base = device(seed,'keep')[0]
            for k in kinds:
                src, target = device(seed,k)
                self.assertEqual(base,src)
                self.assertTrue(minimal(target))
                self.assertEqual(set(target['labels']),set(base['labels']))
                self.assertTrue(all(0<=a<4 for a in target['labels']))
                shapes[k].add(shape(target))
                if k in ('escape','nest'):
                    # A graph with any redirects among three old states,
                    # including the full one-edge library, cannot suffice.
                    self.assertTrue(5<=len(target['labels'])<=9)
                    self.assertNotEqual(shape(target),shape(src))
                for w in words:
                    if k=='relabel':
                        self.assertTrue(all(a!=b for a,b in zip(trace(src,w),trace(target,w))))
                    else:
                        self.assertEqual(trace(src,w),trace(target,w))
        for k in kinds:
            self.assertGreaterEqual(len(shapes[k]),10)
        self.assertFalse(shapes['escape'] & shapes['nest'])

    def test_controls(self):
        for k in ('keep','relabel'):
            base, target = device(54,k)
            for word in product(range(4),repeat=4):
                a, b = trace(base,word),trace(target,word)
                self.assertEqual(a==b, k=='keep')
        with self.assertRaises(ValueError):
            device(1,'unknown')


if __name__=='__main__':
    unittest.main()
