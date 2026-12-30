"""Run tests with python -m unittest revise.test_induce.
Run a post-hoc development replay with python -m revise.test_induce PATH/units.jsonl.
Input purchase logs determine the fitting rows. No new interventions here.
"""
import json
import sys
import time
import unittest

import numpy as np
from . import induce
from .program import value, compile_graph, pos
from lab.graph import Program


class TestInduce(unittest.TestCase):
    def test_prior(self):
        p = induce.fit(induce.practice(100))
        for k in p:
            self.assertAlmostEqual(float(p[k].sum()), 1.)
            self.assertGreater(np.min(p[k]), 0)
            np.testing.assert_allclose(p[k], p[k][::-1])
        self.assertEqual(len(induce._domain(4)[0]), 64594)
        self.assertFalse(np.allclose(p[4], induce.fit(induce.practice(100, 20))[4]))

    def test_unseen(self):
        # Compare two different observed device populations. Three-bit
        # interventions influence a previously unobserved four-input response.
        X = induce._cube(4)
        Y = X[:, 0] | (X[:, 1] ^ (X[:, 2] & X[:, 3]))
        rng = np.random.default_rng(123)
        A = induce.fit(induce.practice(512))
        B = induce.fit(rng.integers(2, size=(512, 8)))
        for _ in range(30):
            train = rng.choice(16, 9, replace=False)
            preds = []
            for prior in (A, B):
                ast = induce.solve(X[train], Y[train], prior=prior)
                pred = value(ast, X)
                np.testing.assert_array_equal(pred[train], Y[train])
                preds.append(pred)
            if np.any(preds[0] != preds[1]):
                return
        self.fail("different practice never changed a completion")

    def test_export(self):
        X = induce._cube(10).astype(np.uint8)
        y = ((X[:, 1] ^ X[:, 4]) | (X[:, 1] & X[:, 7])) ^ X[:, 2]
        t = induce.solve(X, y)
        graph = Program.load(compile_graph(t, 10))
        outputs = np.array([graph.run(x.tolist())[-1] for x in X])
        np.testing.assert_array_equal(outputs ^ int(pos(t)[1]), y)
        for z in (0, 1):
            task = np.full(len(X), z)
            np.testing.assert_array_equal(value(induce.solve(X, task), X), task)

    def test_fallback_and_invalid(self):
        stats = {}
        induce.solve([[1], [1]], [0, 1], stats)
        self.assertIn("fallback", stats)
        with self.assertRaises(ValueError):
            induce.solve([[1, 2]], [1])


def screen(path):
    """Aggregate post-hoc comparison on withheld rows at two caps.
    Uses hidden support *only* after fitting for identifying novel cells.
    Restrict goals to the complement of all 32 purchases at both caps.
    """
    from .experiment import terminal
    from . import host, freecold
    from .test_host import relevant
    t = time.process_time()
    prior = induce.fit(induce.practice())
    shuffled = induce.fit(np.random.default_rng(83).permuted(induce.practice(), axis=1))
    print("prior_fit_cpu", round(time.process_time() - t, 4))
    arms = ("live", "freecold", "uniform", "shuffled", "learned")
    by_key = {}
    runtime = []
    with open(path) as f:
        for r in map(json.loads, f):
            if r["domain"] != "event":
                continue
            X, y, first = host.episode(r["kind"], r["seed"])
            ids = r["ids"]
            if (len(set(ids)) != 32 or ids[:8] != first or list(y[ids]) != r["y"]):
                raise ValueError("transcript disagreement")
            held = np.ones(len(X), dtype=bool)
            held[ids] = False
            for n in [16, 32]:
                a = r["trees"]["live" if n == 16 else "revise_32"]
                rows = ids[:n]
                obs = X[rows], r["y"][:n]
                b = freecold.solve(*obs)
                c = induce.solve(*obs, learned=False)
                d = induce.solve(*obs, prior=shuffled)
                start = time.process_time()
                e = induce.solve(*obs, prior=prior)
                runtime.append(time.process_time() - start)
                # post hoc scoring only
                sig = induce._compress(X[:, relevant(y)])
                novel = held & ~np.isin(sig, sig[rows])
                key = (r["policy"], r["kind"], n)
                table = by_key.setdefault(key, np.zeros((len(arms), 5)))
                for j, ast in enumerate((a, b, c, d, e)):
                    correct = terminal(X, ast, rows, r["y"][:n]) == y
                    table[j] += [correct[held].sum(), held.sum(),
                                 correct[novel].sum(), novel.sum(), bool(novel.any())]
    print("arms", *arms, "mean solve CPU ms", round(1000 * np.mean(runtime), 3))
    for key in sorted(by_key):
        t = by_key[key]
        print(*key, "held", (t[:, 0] / t[:, 1]).round(4),
              "novel", (t[:, 2] / t[:, 3]).round(4) if t[0, 3] else "undefined",
              "novel_rows", int(t[0, 3]), "episodes_with_novel", int(t[0, 4]))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        screen(sys.argv[1])
    else:
        unittest.main()
