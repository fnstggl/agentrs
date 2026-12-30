import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "v3cpu"))
import regrade as R                                                                          # noqa: E402

WORDS = ["", *R.ONE, *R.TWO, "1", "2", "3", "4", "5", "0.5", "3.142", *(f"x{i}" for i in range(14))]
code = lambda *w: [WORDS.index(q) for q in w]


def test_postfix_programs_say_what_is_written():
    X = np.random.default_rng(0).uniform(1, 5, (40, 14))
    v = R.value(code("x0", "x1", "sub", "x2", "x3", "sub", "mul") + [0, 0], WORDS, X)
    assert np.allclose(v, (X[:, 0] - X[:, 1]) * (X[:, 2] - X[:, 3]))
    assert np.allclose(R.value(code("3.142", "x4", "div", "root", "cos"), WORDS, X), np.cos(np.sqrt(np.pi / X[:, 4])))
    assert R.value(code("x0", "neg", "log"), WORDS, X) is None and R.value(code("2", "3", "add"), WORDS, X) is None and R.value(code("x0", "x1"), WORDS, X) is None


FILE = os.path.join(HERE, "..", "..", "..", "results", "swm3", "v3cpu", "dev", "mixed_fork57.npz")      # made by the GPU worker's own program (fork57_F161.patch, on a processor), three practice formulas of volume I
BANK = os.path.join(HERE, "..", "..", "..", "results", "swm3", "v3cpu", "LIBRARY1.npz")
HAVE = ("ordinary search", "pooled restart", "graph from before", R.LOOK, "common state")
WANT = R.expected(["I.12.1", "I.12.4", "I.14.3"], (16,), HAVE, "8929ee3caefe8b45c010d3cb30c616053b3af381fff25a8e499216ca59b3af22")


def test_a_real_mixed_export_is_met_and_every_fault_is_refused(tmp_path):
    E = dict(np.load(FILE))
    path, L = str(tmp_path / "e.npz"), "16/library lookup/"

    def said(want=WANT, **q):
        np.savez(path, **{a: v for a, v in (E | {a.replace("__", "/"): v for a, v in q.items()}).items() if v is not None})
        return R.fork(path, want, BANK)
    good = said()
    assert good["accepted"], good["faults"]
    assert all(good[f"16/{a}"]["fits"] == 6 for a in HAVE) and good[L[:-1]]["two inputs exchanged are seen in"] == "3 of 3"
    assert any("investigator" in f for f in said(WANT | {"arms": list(R.ARMS)})["faults"])                          # an arm that was promised is missing
    for q in ("item", "columns", "bank", "loss", "bill"):
        assert not said(**{L + q: None})["accepted"], q
    assert not said(WANT | {"bank": "0" * 64})["accepted"] and not said(**{L + "bank": np.array("0" * 64)})["accepted"]
    assert any("targets" in f for f in said(WANT | {"formulas": WANT["formulas"] + ["I.25.13"]})["faults"])      # a target lost on the way
    assert any("horizons" in f for f in said(WANT | {"locks": [16, 64]})["faults"])
    p = E["16/ordinary search/program"].copy()
    p[1] = 0
    assert any("empty program" in f for f in said(**{"16/ordinary search/program": p})["faults"])
    c = E[L + "columns"].copy()
    c[0, :2] = c[0, 1::-1]
    assert not said(**{L + "columns": c})["accepted"]
    paid = E["16/receipts"].copy()
    paid[2, 5] = next(j for j in range(512) if j not in paid[2])
    assert [f for f in said(**{"16/receipts": paid})["faults"]] == ["16: rows fitted are not the rows paid"]      # though every score agrees
    n = E["formulas"].copy()
    n[1] = n[0]
    assert any("twice" in f for f in said(formulas=n)["faults"])
    lost = E["16/pooled restart/loss"].copy()
    lost[0, 0] = np.nan
    assert not said(**{"16/pooled restart/loss": lost})["accepted"]
    assert not said(**{"16/pooled restart/against": np.array("questions")})["accepted"]


def test_questions_do_not_move_one_another_when_values_are_ranked_among_the_pool():
    E, bank = dict(np.load(FILE)), dict(np.load(BANK))
    X, Z, y, k, r = E["X"][0].astype(float), E["Z"][0].astype(float), E["y"][0].astype(int), int(E["k"][0]), E["16/rows"][0].astype(int)
    for lock in (E["16/ordinary search/program"][0].tolist(), (int(E["16/library lookup/item"][0]), E["16/library lookup/columns"][0].tolist())):
        go = lambda Z, a="pool": R.refit(lock, E["words"].tolist(), X, y, k, Z, r, bank, a)
        other = np.concatenate([Z[:100], 1 + .5 * (Z[100:] - 1)])
        assert np.array_equal(go(Z)[:100], go(other)[:100])
        if isinstance(lock, list):
            assert np.abs(go(Z, "questions")[:100] - go(other, "questions")[:100]).max() > .01      # why ranks among the questions were given up


def test_a_remembered_computation_of_the_asked_family_is_refused_although_every_number_is_right(tmp_path):
    """F162: own item, and another formula of the same ordering, both honestly graded; the export's own family field says what it likes"""
    E, bank = dict(np.load(FILE)), dict(np.load(BANK))
    path, L, names, source = str(tmp_path / "e.npz"), "16/library lookup/", E["formulas"].tolist(), bank["source"].tolist()

    def planted(target, name, item, columns):
        """Problem ``target`` stands in the export as formula ``name`` and is answered by ``item``"""
        q = {a: v.copy() for a, v in E.items()}
        i, j, k = names.index(target), source.index(item), int(E["k"][names.index(target)])
        q["formulas"] = np.array([name if n == target else n for n in names])
        q["family"] = np.arange(100, 100 + len(names))                                       # renumbered
        q[L + "item"][i], q[L + "columns"][i] = j, columns + [-1] * (9 - len(columns))
        X, Z, y, yq = E["X"][i].astype(float), E["Z"][i].astype(float), E["y"][i].astype(int), E["yq"][i].astype(int)
        for f, r in enumerate(("rows", "more")):
            P = R.refit((j, columns), E["words"].tolist(), X, y, k, Z, E[f"16/{r}"][i].astype(int), bank, "pool")
            q[f"{L}chances{f}"][i, :, :k], q[L + "loss"][i, f] = P, -np.log(np.maximum(P[np.arange(len(yq)), yq], 1e-4)).mean()
        np.savez(path, **q)
        return R.fork(path, WANT | {"formulas": sorted(q["formulas"].tolist())}, BANK)
    assert planted("I.12.4", "I.12.4", "I.12.4", [0, 1, 2])["faults"] == ["16/library lookup/ I.12.4: the item of I.12.4 is of the asked family"]
    assert R.FM.families()["I.39.11"] == R.FM.families()["I.47.23"]
    assert planted("I.12.4", "I.39.11", "I.47.23", [0, 1, 2])["faults"] == ["16/library lookup/ I.39.11: the item of I.47.23 is of the asked family"]
    free = planted("I.12.4", "I.12.4", "I.18.12", [2, 0, 1])
    assert free["accepted"], free["faults"]
