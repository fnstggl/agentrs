import copy
import json
import unittest

import investigate as run
import numpy as np
import science as sci
import successor as succ
import crossover as cross
from kernels import Space, Task, check, dynamic, execute, lower, reference


class Kernels(unittest.TestCase):
    def test_all_programs(self):
        sp = Space(Task((4, 8, 3, 7, 5), "CSFC"))
        a = sp.task.inputs(98)
        self.assertEqual(len(sp.code), 80)
        for code in sp.code:
            check(execute(code, a), reference(a))

    def test_illegal_programs(self):
        for bad in [[0, 1, 0], [[1, 0, 1], 2, 0], [[0, 1, 0], 1, 0],
                    [[0, 1, 4], 2, 0], [[True, 1, 0], 2, 0], ["pack", -1], ["eval", "x"]]:
            with self.assertRaises(ValueError):
                lower(bad, 3)

    def test_wrong_answers(self):
        y = np.ones((5, 3), np.float32)
        for bad in (y*0, y*np.nan, y.T, y.astype(np.float64), np.asfortranarray(y)):
            with self.assertRaises(ValueError):
                check(bad, y)

    def test_dynamic_optimum(self):
        for n in (4, 5, 6):
            sp = Space(run.task_for(n, 99))
            self.assertEqual(sp.x[sp.dp, 1], sp.x[:, 1].min())
            self.assertEqual(dynamic(sp.task), (sp.trees[sp.dp], sp.trees[sp.packed_dp]))


class Experiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = run.run(5, 2, 1)
        cls.row = json.loads(json.dumps(cls.out["cases"][0]))

    def test_fresh_rebuild(self):
        run.audit(self.row)
        self.assertEqual(len(self.row["judged_ns"]["new"]), 7)
        self.assertIn("multi_dot", self.row["judged_ns"])
        p = {k: self.row[k] for k in ("dims", "layout", "exports")}
        self.assertEqual(run.digest([p]), self.out["decision_digest"])
        p["exports"]["new"] = p["exports"]["eight"]
        times = run.judge(p, 10, rounds=2)
        self.assertEqual(times["new"], times["eight"])

    def test_blind_and_state_removal(self):
        x = np.random.default_rng(7).normal(size=(40, 5))
        prior = np.full(40, 4.)
        h = [dict(id=i, ns=10+i) for i in range(8)]
        flipped = [dict(id=i, ns=1e6/(10+i)) for i in range(8)]
        def ask(arm, x, prior, hist, rng):
            return run.act(run.propose, sci.init(0), x, prior, hist, rng, arm)
        for arm in ("blind", "reset", "geometry"):
            self.assertEqual(ask(arm, x, prior, h, None),
                             ask(arm, x, prior, flipped, None))
        self.assertNotEqual(ask("new", x, prior, h, None)[0],
                            ask("new", x, prior, flipped, None)[0])
        self.assertEqual(ask("new", x, prior, h, None),
                         ask("crossed", x, prior, [dict(id=i, ns=17-i) for i in range(8)], None))

    def test_gradient(self):
        x, y = sci.world(21, "bend")
        p = sci.init(12)
        p[1][:] = 0.3
        loss = lambda: sci.objective(p, x, y, list(range(8)), list(range(8, 28)))
        for j, index in [(0, (3, 7)), (1, 17)]:
            predicted = loss()[1][j][index]
            p[j][index] += 1e-5
            hi = loss()[0]
            p[j][index] -= 2e-5
            lo = loss()[0]
            p[j][index] += 1e-5
            self.assertAlmostEqual(predicted, (hi-lo)/2e-5, places=6)

    def test_zero_and_learned(self):
        x, y = sci.world(404, "switch")
        args = (x, np.zeros(len(x)), list(range(8)), y[:8])
        base = sci.update(None, *args)[0]
        np.testing.assert_array_equal(sci.update(sci.init(0), *args)[0], base)
        params, count = sci.train(9, 32)
        self.assertGreater(count, 0)
        self.assertGreater(np.max(np.abs(sci.update(params, *args)[0] - base)), 1e-4)

    def test_successor_blinding(self):
        params, cost = succ.fit(8, 12)
        self.assertEqual(cost["candidate_fits"], 96)
        x, y = succ.pair(77, "wave")
        ids = list(range(8))
        for arm in ("blind", "spread"):
            self.assertEqual(succ.decide(params, x[:48], ids, y[:8], arm),
                             succ.decide(params, x[:48], ids, y[:8]*-3, arm))
        self.assertEqual(succ.decide(params, x[:48], ids, y[:8][::-1], "active"),
                         succ.decide(params, x[:48], ids, y[:8], "crossed"))
        row = succ.episode(params, 77, "wave")
        for arm in ("active", "blind", "spread", "crossed", "uniform"):
            self.assertEqual(len(set(row[arm][2])), 8)
            self.assertTrue(all(8 <= i < 48 for i in row[arm][2]))
        self.assertAlmostEqual(row["none"][0], row["none"][1])

    def test_future_labels_do_not_choose_probes(self):
        from unittest.mock import patch
        params, _ = succ.fit(9, 10)
        x, y = succ.pair(54, "switch")
        a = succ.episode(params, 54, "switch")
        y[48:] *= -10
        with patch.object(succ, "pair", return_value=(x, y)):
            b = succ.episode(params, 54, "switch")
        self.assertNotEqual(a["active"][0], b["active"][0])
        for arm in succ.ARMS:
            self.assertEqual(a[arm][2], b[arm][2])

    def test_crossover_fork(self):
        cell = cross.cell(sci.init(5), 287, "switch")
        for row in cell.values():
            self.assertEqual(row["base"], row["adapt"])
            self.assertEqual(row["base"][0], cell["uniform"]["base"][0])
        self.assertEqual(cell["base"], cell["adapt"])

    def test_reject_mutants(self):
        for mutation in ("prefix", "duplicate", "budget", "export", "missing", "bad_time", "control", "replay"):
            row = copy.deepcopy(self.row)
            ev = row["records"]["new"]["events"]
            if mutation == "prefix":
                ev[0]["ns"] += 1
            if mutation == "duplicate":
                ev[12] = ev[11]
            if mutation == "budget":
                ev.pop()
            if mutation == "export":
                row["exports"]["new"] = []
            if mutation == "missing":
                del row["records"]["random"]
            if mutation == "bad_time":
                ev[-1]["ns"] = 0
            if mutation == "control":
                row["exports"]["dp"] = []
            if mutation == "replay":
                row["records"]["replay"]["events"][-1]["id"] = ev[0]["id"]
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                run.audit(row)


if __name__ == "__main__":
    unittest.main()
