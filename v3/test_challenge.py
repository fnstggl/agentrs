"""Run python -B -m unittest -v test_challenge from this directory.
Engineered test fixtures only. They can NEVER count as a researcher.
"""
import unittest

import challenge


def graph(op):
    return {"nodes": [dict(id="z", op=op, args=["x", "y"])], "output": "z"}


class Fixture:
    def begin(self, context):
        return context["probes"], "A"

    def resume(self, snapshot, feedback):
        obs = feedback["observations"]

        def error(op):
            f = challenge.OPS[op]
            a, b, c = obs[0]
            return sum((f(a, b)*z - f(x, y)*c)**2 for x, y, z in obs)

        op = min(("add", "sub", "mul"), key=error)
        action = max(snapshot, key=lambda a: abs(challenge.OPS[op](*snapshot[a])))
        snapshot.clear()  # This breaks the harness if a snapshot is aliased.
        return dict(action=action, graph=graph(op))


class Tests(unittest.TestCase):
    def test_crossover(self):
        trial = challenge.run(Fixture(), seed=204)
        self.assertEqual(trial["verdict"], "SUPPORTED_DIAGNOSTIC", trial["reason"])
        self.assertEqual(trial, challenge.run(Fixture(), seed=204))
        for row in trial["rows"]:
            self.assertLess(max(row["own"]), 1e-12)
            self.assertGreater(min(row["swap_graph"] + row["swap_action"]), .99)

    def test_static_and_disconnected(self):
        class Blind(Fixture):
            def resume(self, snapshot, feedback):
                return dict(action="B", graph=graph("add"))

        class Disconnected(Fixture):
            def resume(self, snapshot, feedback):
                return dict(super().resume(snapshot, feedback), graph=graph("mul"))

        self.assertEqual(challenge.run(Blind(), seed=4)["verdict"], "NO_EFFECT")
        self.assertEqual(challenge.run(Disconnected(), seed=4)["verdict"], "INCONCLUSIVE")

    def test_invalid(self):
        class Bad(Fixture):
            def resume(self, snapshot, feedback):
                return dict(action="A", graph=graph("missing"))

        class OrderLeak(Fixture):
            counter = 0

            def resume(self, snapshot, feedback):
                self.counter += 1
                return dict(action="AB"[self.counter % 2], graph=graph("mul"))

        for model in [Bad(), OrderLeak()]:
            self.assertEqual(challenge.run(model, seed=31)["verdict"], "INVALID")

    def test_constant_label_and_dead_code(self):
        def g(name, value):
            return dict(nodes=[dict(id=name, op="const", value=value, args=[]),
                               dict(id="z", op="mul", args=[name, "x"])], output="z")
        original = g("w", 1)
        other = g("q", 34)
        other["nodes"][1]["args"].reverse()
        other["nodes"].append(dict(id="dead", op="square", args=["z"]))
        self.assertEqual(challenge.fingerprint(original), challenge.fingerprint(other))
        self.assertNotEqual(challenge.fingerprint(original), challenge.fingerprint(graph("add")))


if __name__ == "__main__":
    unittest.main()
