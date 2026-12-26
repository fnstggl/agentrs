"""Plumbing of the continual library learner with a scripted model ($0): solve -> abstract -> search reuse."""
import json
from types import SimpleNamespace as NS

from swm2.cl import ContinualAgent
from swm2.cl.features import features
from swm2.cl.solve import vote

SOLVE = "```python\ndef transform(grid):\n    return [[2 if c == 1 else c for c in r] for r in grid]\n```"
ABSTRACT = json.dumps({
    "functions": [{"name": "recolour", "kind": "stage", "doc": "replace one colour by another",
                   "code": "def recolour(grid, src, dst):\n    return [[dst if c == src else c for c in r] for r in grid]",
                   "domain": {"src": "colour", "dst": "colour"}}],
    "transform": "def transform(grid):\n    return recolour(grid, src=1, dst=2)"})


class Scripted:
    def __init__(self):
        self.calls = []

    def __call__(self, msgs, max_tokens=0):
        sys_ = msgs[0]["content"]
        self.calls.append("abstract" if "LIBRARY of reusable" in sys_ else "solve")
        text = ABSTRACT if "LIBRARY of reusable" in sys_ else SOLVE
        return NS(text=text, usage=NS(cost_usd=0.001, prompt_tokens=100, completion_tokens=50))


def task(src, dst):
    xs = [[[0, src, 0], [src, src, 0]], [[src, 0, 0], [0, 0, src]], [[0, 0, src], [0, src, src]]]
    f = lambda g: [[dst if c == src else c for c in r] for r in g]
    return [[x, f(x)] for x in xs[:2]], [xs[2]], [f(xs[2])]


def test_learn_then_search_reuse():
    chat = Scripted()
    ag = ContinualAgent(chat, learn=True)
    pairs, tests, outs = task(1, 2)
    r = ag.acquire("a", pairs, tests)
    assert r["path"] == "llm" and r["verified"] and r["preds"][0][0] == outs[0]
    lr = ag.learn(r, pairs, tests)
    assert lr["abstract_ok"] and "recolour" in ag.lib.entries
    assert ag.lib.entries["recolour"]["stats"]["used_tasks"] == ["a"]
    # a DIFFERENT task (other colours) is solved by the composition search, with no model call
    pairs2, tests2, outs2 = task(3, 4)
    n = len(chat.calls)
    r2 = ag.acquire("b", pairs2, tests2)
    assert r2["path"] == "search" and r2["calls"] == 0 and len(chat.calls) == n
    assert r2["preds"][0][0] == outs2[0]
    ag.learn(r2, pairs2, tests2)
    assert ag.lib.entries["recolour"]["stats"]["search_hits"] == 1
    # the same task again: episodic reuse
    r3 = ag.acquire("a", pairs, tests)
    assert r3["path"] == "episode" and r3["calls"] == 0


def test_memoryless_baseline_is_plain_llm():
    chat = Scripted()
    ag = ContinualAgent(chat, learn=False)
    pairs, tests, outs = task(1, 2)
    r = ag.acquire("a", pairs, tests)
    assert r["path"] == "llm" and r["shown"] == [] and r["calls"] == 2  # one round of k=2
    ag.learn(r, pairs, tests)
    assert len(ag.lib) == 0 and chat.calls.count("abstract") == 0


def test_vote_and_features():
    p = vote([[[[1]]], [[[2]]], [[[1]]]], 1)
    assert p[0][0] == [[1]] and p[0][1] == [[2]]
    pairs, _, _ = task(1, 2)
    toks = features(pairs)
    assert "same_shape" in toks and "new_colours" in toks


def test_ground_gate_shows_only_relevant_entries():
    chat = Scripted()
    ag = ContinualAgent(chat, learn=True)
    pairs, tests, _ = task(1, 2)
    ag.learn(ag.acquire("a", pairs, tests), pairs, tests)
    from swm2.cl.solve import ground
    names = list(ag.lib.entries)
    assert ground(ag.lib, names, *task(3, 4)[:2])["recolour"] > 0          # recolouring task: relevant
    flip = [[[[1, 0], [0, 0]], [[0, 0], [0, 1]]], [[[0, 1], [0, 0]], [[0, 0], [1, 0]]]]
    assert ground(ag.lib, names, flip, [[[1, 0], [0, 0]]])["recolour"] == 0  # a geometric task: not relevant
    ag2 = ContinualAgent(chat, state=ag.state(), learn=False, cfg={"api_gate": "ground", "use_search": False})
    r = ag2.acquire("c", flip, [[[1, 0], [0, 0]]])
    assert r["shown"] == []                                                   # memoryless prompt when nothing fits


# ---------------------------------------------------------------- object rules: learned pieces recombine (no model)
P_SIZE = ("def has_size(obj, objs, grid, n):\n    return len(obj) == n", "predicate", {"n": [1, 2, 3, 4]})
P_LARGEST = ("def is_largest(obj, objs, grid):\n    return len(obj) == max(len(o) for o in objs)", "predicate", {})
A_RECOL = ("def recolour_object(grid, obj, objs, colour):\n    g = [r[:] for r in grid]\n    for r, c, _ in obj:\n"
           "        g[r][c] = colour\n    return g", "action", {"colour": "colour"})
A_DELETE = ("def delete_object(grid, obj, objs):\n    g = [r[:] for r in grid]\n    for r, c, _ in obj:\n"
            "        g[r][c] = 0\n    return g", "action", {})


def fn(spec, doc="x"):
    code, kind, dom = spec
    return {"name": code.split("(")[0][4:], "kind": kind, "doc": doc, "code": code, "domain": dom}


def grid_task(colour, rule):
    xs = [[[colour, 0, colour, 0], [0, 0, 0, 0], [colour, colour, 0, colour], [colour, colour, 0, colour]],
          [[0, colour, 0, 0], [0, 0, 0, 0], [colour, colour, colour, 0], [0, 0, 0, colour]],
          [[colour, colour, 0, colour], [colour, colour, 0, 0], [0, 0, 0, 0], [0, colour, colour, 0]]]
    if colour == 4:  # task B: a medium object that is neither size 1 nor the largest
        xs[1] = [[colour, colour, 0, 0], [0, 0, 0, 0], [colour, colour, colour, 0], [0, 0, 0, colour]]
    return [[x, rule(x)] for x in xs[:2]], [xs[2]], [rule(xs[2])]


def comps(g):
    h, w, seen, out = len(g), len(g[0]), set(), []
    for i in range(h):
        for j in range(w):
            if g[i][j] and (i, j) not in seen:
                st, cells = [(i, j)], []
                seen.add((i, j))
                while st:
                    a, b = st.pop()
                    cells.append((a, b))
                    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        x, y = a + da, b + db
                        if 0 <= x < h and 0 <= y < w and (x, y) not in seen and g[x][y] == g[a][b]:
                            seen.add((x, y))
                            st.append((x, y))
                out.append(cells)
    return out


def rule_A(g):  # size-1 objects -> colour 2
    g2 = [r[:] for r in g]
    for o in comps(g):
        if len(o) == 1:
            for r, c in o:
                g2[r][c] = 2
    return g2


def rule_B(g):  # delete the largest object
    g2 = [r[:] for r in g]
    os_ = comps(g)
    m = max(len(o) for o in os_)
    for o in os_:
        if len(o) == m:
            for r, c in o:
                g2[r][c] = 0
    return g2


def rule_C(g):  # delete size-1 objects: a NEW combination of A's predicate and B's action
    g2 = [r[:] for r in g]
    for o in comps(g):
        if len(o) == 1:
            for r, c in o:
                g2[r][c] = 0
    return g2


class ScriptedObj:
    """Answers by the task's colour: 1 -> task A, 4 -> task B (never used for C: C must need no call)."""

    def __init__(self):
        self.calls = []

    def __call__(self, msgs, max_tokens=0):
        user = msgs[1]["content"]
        a = "\n1" in user or "1\n" in user
        if "LIBRARY of reusable" in msgs[0]["content"]:
            self.calls.append("abstract")
            if a:
                body = {"functions": [fn(P_SIZE), fn(A_RECOL)], "transform": "def transform(grid):\n    return apply_rule("
                        "grid, objects_by_colour_4, has_size, recolour_object, {}, {'n': 1}, {'colour': 2})"}
            else:
                body = {"functions": [fn(P_LARGEST), fn(A_DELETE)], "transform": "def transform(grid):\n    return "
                        "apply_rule(grid, objects_by_colour_4, is_largest, delete_object)"}
            text = json.dumps(body)
        else:
            self.calls.append("solve")
            import inspect
            src = inspect.getsource(comps) + "\n" + inspect.getsource(rule_A if a else rule_B)
            text = "```python\n" + src + f"\ndef transform(grid):\n    return {'rule_A' if a else 'rule_B'}(grid)\n```"
        return NS(text=text, usage=NS(cost_usd=0.001, prompt_tokens=100, completion_tokens=50))


def test_object_rule_pieces_recombine_without_model_calls():
    chat = ScriptedObj()
    ag = ContinualAgent(chat, learn=True, cfg={"base": True})
    for colour, rule, key in ((1, rule_A, "A"), (4, rule_B, "B")):
        pairs, tests, outs = grid_task(colour, rule)
        r = ag.acquire(key, pairs, tests)
        assert r["path"] == "llm" and r["preds"][0][0] == outs[0], r["path"]
        lr = ag.learn(r, pairs, tests)
        assert lr["abstract_ok"], lr
    kinds = {e["kind"] for e in ag.lib.entries.values()}
    assert {"objects", "predicate", "action"} <= kinds
    n = len(chat.calls)
    pairs, tests, outs = grid_task(6, rule_C)
    r = ag.acquire("C", pairs, tests)
    assert r["path"] == "rule" and r["calls"] == 0 and len(chat.calls) == n, r.get("rule_search")
    assert r["rule"]["pred"] == "has_size" and r["rule"]["act"] == "delete_object"
    assert r["preds"][0][0] == outs[0]


def test_learn_batch_matches_sequential_admission():
    chat = ScriptedObj()
    a1 = ContinualAgent(chat, learn=True, cfg={"base": True})
    items = []
    for colour, rule, key in ((1, rule_A, "A"), (4, rule_B, "B")):
        pairs, tests, _ = grid_task(colour, rule)
        items.append((a1.acquire(key, pairs, tests), pairs, tests))
    outs = a1.learn_batch(items)
    assert all(o["abstract_ok"] for o in outs)
    assert {"has_size", "recolour_object", "is_largest", "delete_object"} <= set(a1.lib.entries)
    assert len(a1.bank) == 2 and len(a1.episodes) == 2
    pairs, tests, outs_c = grid_task(6, rule_C)
    r = a1.acquire("C", pairs, tests)
    assert r["path"] == "rule" and r["preds"][0][0] == outs_c[0]


def test_used_names_counts_functions_passed_as_values_and_contract_rejects_bad_typed_entries():
    from swm2.cl.learn import _sig, used_names
    from swm2.cl.objrule import base_library
    lib = base_library()
    prog = "def transform(grid):\n    return apply_rule(grid, objects_multicolour, is_x, act_y)"
    assert "objects_multicolour" in used_names(lib, prog)
    bad = {"name": "bad_pred", "kind": "predicate", "domain": {}, "code": "def bad_pred(obj, objs, grid):\n    r, c = obj[0]\n    return r > 0"}
    good = {"name": "good_pred", "kind": "predicate", "domain": {}, "code": "def good_pred(obj, objs, grid):\n    r, c, k = obj[0]\n    return r > 0"}
    assert _sig(bad, lib.source()) == ""
    assert _sig(good, lib.source()) != ""


class ScriptedParts:
    """Answers the part engine's narrow questions: a size-1 predicate, then the action the prompt's task needs."""

    def __init__(self):
        self.asked = []

    def __call__(self, msgs, max_tokens=0):
        import re
        u = msgs[0]["content"]
        name = re.search(r"def (\w+)\(", u).group(1)
        if "is True exactly for the changing objects" in u or "True exactly for the changing" in u:
            self.asked.append("pred")
            code = f"def {name}(obj, objs, grid):\n    return len(obj) == 1"
        else:
            self.asked.append("act")
            colour = 0 if "\n6" in u or "6\n" in u else 2
            code = (f"def {name}(grid, obj, objs):\n    g = [r[:] for r in grid]\n    for r, c, _ in obj:\n"
                    f"        g[r][c] = {colour}\n    return g")
        return NS(text=f"```python\n{code}\n```", usage=NS(cost_usd=0.0005, prompt_tokens=10, completion_tokens=10))


def test_part_engine_learns_parts_and_reuses_them_on_a_new_task():
    from swm2.cl.decompose import PartEngine
    from swm2.cl.objrule import base_library
    chat = ScriptedParts()
    eng = PartEngine(base_library(), chat, chat)
    pairs, tests, outs = grid_task(1, rule_A)            # size-1 objects -> colour 2
    r = eng.acquire("A", pairs, tests)
    assert r["path"] == "narrow_pred_action" and r["test_outs"][0] == outs[0], r
    assert chat.asked == ["pred", "act"]
    pairs, tests, outs = grid_task(6, rule_C)            # size-1 objects deleted: the predicate is REUSED
    r = eng.acquire("C", pairs, tests)
    assert r["path"] == "narrow_action" and r["test_outs"][0] == outs[0], r
    assert chat.asked == ["pred", "act", "act"]          # no second predicate question
    pairs, tests, outs = grid_task(4, rule_A)            # a third task needing both known parts: zero calls
    n = len(chat.asked)
    r = eng.acquire("A2", pairs, tests)
    assert r["path"] == "parts" and r["calls"] == 0 and len(chat.asked) == n and r["test_outs"][0] == outs[0]


def test_part_engine_describes_objects_beyond_row_and_column_nine():
    from swm2.cl.decompose import PartEngine
    from swm2.cl.objrule import base_library
    eng = PartEngine(base_library(), None, None)
    x = [[0] * 14 for _ in range(14)]
    x[12][11] = 3
    y = [r[:] for r in x]
    y[12][11] = 5
    d = eng._changed_desc([[x, y], [x, y]], "objects_by_colour_4")
    assert "rows 12-12, cols 11-11" in d
