"""Development fixtures. The structural tests use only outgoing transitions."""
from itertools import combinations, permutations
import unittest
from lab.worlds.tread import device, read


def _period(graph, a):
    s = 0
    for n in range(1, 17):
        s = graph[s][a]
        if s == 0:
            return n
    raise AssertionError('nonperiodic move')


def _reachable(graph, keys):
    queue = [0]
    for s in queue:
        for a in keys:
            t = graph[s][a]
            if t not in queue:
                queue.append(t)
    return len(queue)


def _classes(graph, colors):
    while True:
        ids = {}
        out = []
        for s, row in enumerate(graph):
            key = (colors[s], *(colors[t] for t in row))
            out.append(ids.setdefault(key, len(ids)))
        if len(ids) == len(set(colors)):
            return len(ids)
        colors = out


class Tread(unittest.TestCase):
    def test_terminal(self):
        d = device(100, 100, 'practice')
        self.assertEqual(read(d, ()), d['labels'][0])
        for a,b in permutations(range(4),2):
            self.assertEqual(read(d, [a,b]), d['labels'][d['graph'][d['graph'][0][a]][b]])
        for bad in (-1, 4, True, .5):
            with self.assertRaises((TypeError, ValueError)):
                read(d, [bad])
        with self.assertRaises(ValueError):
            device(100, 100, 'unavailable')

    def test_graphs(self):
        for h in range(100, 105):
            base = device(h, 100, 'keep')['graph']
            opposite = [(a,b) for a,b in combinations(range(4),2) if base[base[0][a]][b] == 0]
            self.assertEqual(len(opposite), 2)
            for j in range(100, 105):
                source = device(h, j, 'keep')
                self.assertEqual(source['graph'], base)
                for k,n in [('keep',0), ('relabel',0), ('practice',1), ('two',2), ('three',3)]:
                    d = device(h, j, k)
                    self.assertEqual(device(h, j, k), d)
                    graph, y = d['graph'], d['labels']
                    self.assertEqual(y, [z ^ int(k=='relabel') for z in source['labels']])
                    self.assertEqual(y.count(1), 8)
                    self.assertEqual(_reachable(graph, range(4)), 16)
                    self.assertEqual(_classes(graph, y), 16)
                    self.assertEqual(len(set(graph[0])), 4)
                    for row, old in zip(graph, base):
                        self.assertEqual(sum(a!=b for a,b in zip(row, old)), n)
                    if n >= 2:
                        # Every possible single edit, regardless of command
                        # permutation or state numbering, has a two-step return
                        # with different commands. Check its absence directly.
                        self.assertFalse(any(graph[graph[0][a]][b] == 0
                                             for a,b in permutations(range(4),2)))
                        count = sum(_period(graph,a) == 4 for a in range(4))
                        if n == 2:
                            self.assertGreaterEqual(count, 3)
                        else:
                            self.assertEqual(count, 2)
                            # Two preserved transverse directions would
                            # together reach every position.
                            for a,b in combinations(range(4),2):
                                if (a,b) not in opposite:
                                    self.assertLess(_reachable(graph, (a,b)), 16)
