"""Deliberately synthetic test doubles, never research evidence."""
import unittest
import intervene


def decision(s, x):
    return dict(action=x, graph=x, update=x, cost=3)


def deploy(action, graph, update, seed):
    return 7*(action == b"b") + 3*(graph == b"b") + (update == b"b"), 7


class Tests(unittest.TestCase):
    def run_case(self, **kw):
        options = dict(snapshot=b"private", factual=b"a", swapped=b"b", decide=decision,
                       topology=lambda x:x, deploy=deploy, seed=7, cap=10)
        return intervene.run(**dict(options, **kw))

    def test_separate_effects(self):
        r = self.run_case()
        self.assertEqual(len(r["rows"]), 8)
        self.assertEqual(r["feedback_benefit"], 11)
        self.assertEqual(r["graph_replacement_cost"], 3)
        self.assertEqual(r["action_replacement_cost"], 7)
        self.assertEqual(r["update_replacement_cost"], 1)

    def test_blind_and_scalar(self):
        r = self.run_case(decide=lambda s,x:decision(s,b"a"))
        self.assertFalse(r["action_changed"] or r["topology_changed"])
        self.assertEqual(r["feedback_benefit"], 0)
        r = self.run_case(topology=lambda x:b"constant_layout")
        self.assertFalse(r["topology_changed"])
        self.assertGreater(r["graph_replacement_cost"], 0)

    def test_cost_and_leak(self):
        with self.assertRaises(ValueError):
            self.run_case(cap=9)
        seq = iter(range(4))
        with self.assertRaisesRegex(ValueError, "order"):
            self.run_case(decide=lambda s,x:dict(decision(s,x),cost=1+next(seq)))
        values = iter(range(9))
        with self.assertRaisesRegex(ValueError, "did not reproduce"):
            self.run_case(deploy=lambda *args:(next(values),7))
