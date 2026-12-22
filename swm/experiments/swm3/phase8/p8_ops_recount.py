"""Independent recount of cycle 11: replay the own-operations learner from an empty start and check every solved task again.

    python p8_ops_recount.py            # both orders in parallel

Every rule that solved a task is written out in full (own names replaced by their definition at that moment) and evaluated by a second,
deliberately simple evaluator that works on Python sets of cells and shares no code with swm2.sl.rules. The outputs it implies are compared
with the raw demonstrations, all alternative supports and, for scoring, the hidden outputs. The replay must equal the registered run.
"""
import json
import multiprocessing as mp
import pickle

import numpy as np

import p8common as C
import p8_ops as X
from p8common import RES, Stream
from swm2.sl import rules as R
from swm2.sl.ops import OpsLearner, produce
from swm2.ws.dsl import PRIMS
from swm2.ws.grid import segment


class Naive:
    """Second evaluator. A rule's value is a set of object numbers."""

    def __init__(self, g, seg):
        self.ctx = segment(g, seg)
        self.o = [dict(cells={(int(r), int(c)) for r, c in zip(o.rows, o.cols)}, col=o.color, raw=o) for o in self.ctx.objs]
        for o in self.o:
            rs, cs = [r for r, _ in o["cells"]], [c for _, c in o["cells"]]
            o["t"], o["b"], o["l"], o["r"], o["n"] = min(rs), max(rs), min(cs), max(cs), len(o["cells"])
        self.H, self.W = g.shape

    def outside(self, q):
        """Cells of the box of q, widened by one, reached from its rim without crossing q (4 directions)."""
        todo, seen = [(q["t"] - 1, q["l"] - 1)], set()
        while todo:
            r, c = todo.pop()
            if (r, c) in seen or (r, c) in q["cells"] or not (q["t"] - 1 <= r <= q["b"] + 1 and q["l"] - 1 <= c <= q["r"] + 1):
                continue
            seen.add((r, c))
            todo += [(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]
        return seen

    def related(self, n, i, j):
        a, b = self.o[i], self.o[j]
        if n == "within":
            return b["n"] > 1 and b["t"] <= a["t"] and a["b"] <= b["b"] and b["l"] <= a["l"] and a["r"] <= b["r"]
        if n == "around":
            return a["n"] > 1 and a["t"] <= b["t"] and b["b"] <= a["b"] and a["l"] <= b["l"] and b["r"] <= a["r"]
        if n == "enclosed":
            return b["t"] <= a["t"] and a["b"] <= b["b"] and b["l"] <= a["l"] and a["r"] <= b["r"] and not (a["cells"] & self.outside(b)) and not (a["cells"] & b["cells"])
        if n == "pocket":
            if b["n"] < 4 or not (b["t"] <= a["t"] and a["b"] <= b["b"] and b["l"] <= a["l"] and a["r"] <= b["r"]):
                return False
            r, c = int(a["raw"].rows[0]), int(a["raw"].cols[0])
            return sum((any((k, c) in b["cells"] for k in range(b["t"], r)), any((k, c) in b["cells"] for k in range(r + 1, b["b"] + 1)),
                        any((r, k) in b["cells"] for k in range(b["l"], c)), any((r, k) in b["cells"] for k in range(c + 1, b["r"] + 1)))) >= 3
        if n == "adjacent":
            return j in self.ctx.neighbours(a["raw"])
        if n == "same_color":
            return a["col"] == b["col"]
        if n == "same_size":
            return a["n"] == b["n"]
        if n == "same_shape":
            return {(r - a["t"], c - a["l"]) for r, c in a["cells"]} == {(r - b["t"], c - b["l"]) for r, c in b["cells"]}
        if n == "same_rows":
            return a["t"] <= b["b"] and b["t"] <= a["b"]
        if n == "same_cols":
            return a["l"] <= b["r"] and b["l"] <= a["r"]
        return {"beyond_up": a["b"] < b["t"], "beyond_down": a["t"] > b["b"], "beyond_left": a["r"] < b["l"], "beyond_right": a["l"] > b["r"]}[n]

    def key(self, k, i):
        o = self.o[i]
        w = o["raw"]
        if k == "holes":
            box = {(r, c) for r in range(o["t"], o["b"] + 1) for c in range(o["l"], o["r"] + 1)}
            return len(box - o["cells"] - self.outside(o))
        return {"size": o["n"], "h": o["b"] - o["t"], "w": o["r"] - o["l"], "row": o["t"] + o["b"], "col": o["l"] + o["r"],
                "colors": len(set(w.colors.tolist())), "minor": sum(c != w.color for c in w.colors.tolist())}[k]

    def value(self, e) -> set:
        n, all_ = e[0], set(range(len(self.o)))
        if len(e) == 1:
            t = {"p_cell": lambda o: o["n"] == 1, "p_line": lambda o: o["n"] > 1 and (o["t"] == o["b"] or o["l"] == o["r"]),
                 "p_diag": lambda o: o["n"] > 1 and o["b"] - o["t"] == o["r"] - o["l"] == o["n"] - 1,
                 "p_mid": lambda o: abs(o["t"] + o["b"] + 1 - self.H) <= 1 and abs(o["l"] + o["r"] + 1 - self.W) <= 1,
                 "p_nearly_rect": lambda o: 2 < o["n"] and .75 <= o["n"] / ((o["b"] - o["t"] + 1) * (o["r"] - o["l"] + 1)) < 1}.get(n)
            if t is None:
                f = PRIMS[n].fn()                                                # properties of the base language (phase 7) are reused
                return {i for i in all_ if f(self.o[i]["raw"], self.ctx)}
            return {i for i in all_ if t(self.o[i])}
        a = self.value(e[1])
        if n == "not":
            return all_ - a
        if n in ("and", "or"):
            return a & self.value(e[2]) if n == "and" else a | self.value(e[2])
        if n[:4] in ("max_", "min_"):
            k = {i: self.key(n[4:], i) for i in a}
            return {i for i in a if k[i] == (max if n[0:3] == "max" else min)(k.values())}
        return {i for i in all_ if any(j != i and self.related(n, i, j) for j in a)}


def replay(o):
    S, D = X._G["S"], X._G["cases"]
    L, bad, n, right, over, self_use, rows = OpsLearner(store=True, build=True), [], 0, 0, 0, 0, []
    for t in Stream(o, S).tids:
        c = D[t]
        A = L.solve(c, 5000)
        over += A.evals > 5000
        if A.solved:
            n += 1
            self_use += any(L.ops[s].born == c.uid for s in R.symbols(A.expr) if s in L.ops)
            e, raw = R.expand(A.expr, L.names), S.task(t, with_alt=True)
            pairs = list(zip(raw.demo_in, raw.demo_out)) + [p for sup in raw.alt_demos for p in sup]

            def out(x):
                return produce(A.goal, x, sum(1 << i for i in Naive(x, A.goal.seg).value(e)))
            same = lambda p, y: p is not None and p.shape == y.shape and bool((p == y).all())
            if not all(same(out(x), y) for x, y in pairs):
                bad.append(t)
            right += all(same(out(x), y) for x, y in zip(raw.test_in, S.test_outputs(t)))
        L.observe(c, A)
        rows.append((t, A.solved, A.evals))
    with (X.OUT / f"test_{o}_own operations_B5000.pkl").open("rb") as h:
        q = pickle.load(h)["rows"]
    return o, {"solved": n, "fail the second evaluator": len(bad), "right on hidden outputs": right, "over budget": over, "own rule born from the same task": self_use,
               "identical to the registered run": sum((x["tid"], x["solved"], x["evals"]) == r for x, r in zip(q, rows)), "of": len(rows)}


if __name__ == "__main__":
    X.setup(type("a", (), {"workers": 2}))
    with mp.get_context("fork").Pool(2) as p:
        res = dict(p.map(replay, X.ORD))
    print(json.dumps(res, indent=1))
    (RES / "ops_recount.json").write_text(json.dumps(res, indent=1))
