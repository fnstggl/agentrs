import unittest
from copy import deepcopy
from random import Random
from lab.prefix_check import certify, verify


class PrefixCheck(unittest.TestCase):
    def test_distinguishing_suffix(self):
        graph = [[1,1,0,0], [1,1,2,1], [2,2,2,2]]
        rows = [([0,2], [0,0,1]), ([1,2], [0,0,2])]
        cert = certify(graph, rows)
        self.assertEqual(cert['prefixes'], 5)
        self.assertEqual(cert['pairs'], 8)
        self.assertEqual(cert['lower'], 4)
        self.assertEqual(cert['witnesses'][0],
                         dict(state=1,u=[0],v=[1],t=[2],yu=1,yv=2))
        self.assertEqual(cert['witnesses'][1]['t'], [])
        self.assertTrue(verify(graph, rows, cert))
        self.assertEqual(cert, certify(graph, list(reversed(rows)) + rows))
        altered = deepcopy(cert)
        altered['witnesses'][0]['t'] = [1]
        self.assertRaises(ValueError, verify, graph, rows, altered)
        altered = deepcopy(cert)
        altered['clique'][0] = altered['clique'][1]
        self.assertRaises(ValueError, verify, graph, rows, altered)

    def test_suffix_inside_observed_path(self):
        g = [[1,1,0,0], [2,2,2,2], [3,3,3,3], [3,3,3,3]]
        rows = [([0,2,3,2],[0,0,0,1,1]), ([1,2,3,1],[0,0,0,2,1])]
        cert = certify(g, rows)
        self.assertEqual(cert['witnesses'][0]['t'], [2,3])
        self.assertTrue(verify(g, rows, cert))

    def test_reset_and_bad_prefix(self):
        g = [[0]*4]
        row = [[0], [2,2]]
        self.assertEqual(certify(g, [row])['lower'], 1)
        self.assertEqual(certify(g, [row])['witnesses'], [])
        self.assertRaises(ValueError, certify, g, [row, ([0,1], [2,1,0])])

    def test_random_transcripts(self):
        rng = Random(8)
        for _ in range(16):
            t = [[rng.randrange(9) for _ in range(4)] for _ in range(9)]
            labels = [rng.randrange(3) for _ in t]
            rows = []
            for j in range(16):
                w = [rng.randrange(4) for _ in range(10)]
                s = 0
                y = [labels[0]]
                for a in w:
                    s = t[s][a]
                    y.append(labels[s])
                rows.append((w,y))
            for graph in [t, [[0]*4]]:
                cert = certify(graph, rows)
                self.assertLessEqual(cert['lower'], len(t))
                self.assertTrue(verify(graph, rows, cert))
                self.assertEqual(bool(cert['witnesses']), graph != t)
