"""The third reader on made-up records, and the trace of draws on the engine: planted leads are found where they are, broken records are refused."""
import copy
import json
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet")
sys.path.insert(0, HERE)
import confirm3 as W  # noqa: E402

RULES = {"tuned AdamW": [0.0] * 12, "searched rule": [0.1] * 12}
A, Z, B = "writes, sees", "12 numbers, sees", "writes, never saw any"


@pytest.fixture(autouse=True)
def rules(monkeypatch):
    monkeypatch.setattr(W.V, "RULES", W.sealed(RULES))


def made(form, seeing, failed=0, seed=0):
    """``form``: {condition: what writing is worth}; ``seeing``: the same for seeing; ``failed``: units whose writing researcher does not work at all."""
    r, U, E = np.random.default_rng(seed), W.UNITS, W.EACH
    ids, org = np.random.default_rng(1).permutation(U * E + 500)[:U * E].reshape(U, E), np.arange(U * E).reshape(U, E) % 22
    who = {k: dict(tag=f"t{i}", **W.V.RECIPE, seeds=list(W.SEEDS), sees=s, write=w, made_by="x", target_steps=5, checkpoint=f"c{i}") for i, (k, (s, w)) in enumerate(W.WHO.items())}
    bank = {"kind": W.BANK, "digest": "d", "plan": W.same(ids), "origins": W.same(org), "tables and kinds": 22, "units": U, "each": E}
    m = W.plain(dict(rules=RULES, bank=bank, files=dict.fromkeys(W.FILES, "f"), engine="e", who=who, arms=W.ARMS, grid=W.GRID, conditions=W.CONDITIONS, sets=W.SETS, claims=W.CLAIMS))
    loss, draws = {}, {}
    for c in W.CONDITIONS:
        base, unit = r.uniform(0.6, 0.95, (U, E)), lambda: r.normal(0, 0.006, (U, 1))
        n = lambda x: (base + x + unit() + r.normal(0, 0.03, (U, E))).round(5)
        loss[c] = {A: n(0), Z: n(form[c]), B: n(seeing[c]), "searched rule": n(form[c] + 0.012), **{f"grid {x}": n(0.05) for x in W.GRID}}
        loss[c][A][:failed] = 1.0 + r.normal(0, 0.001, (failed, E)).round(5)
        loss[c] = {k: v.tolist() for k, v in loss[c].items()}
        draws[c] = {k: [f"{c}{i}" for i in range(96)] for k in loss[c]}
    return dict(manifest=W.sealed(m), problems=ids.tolist(), origin=org.tolist(), names=[str(i) for i in range(22)], loss=loss, draws=draws), m


SAME = dict.fromkeys(W.CONDITIONS, 0.02)


@pytest.mark.parametrize("form,seeing,says", [(SAME, SAME, "both unfamiliar conditions; seeing is worth"), (dict(home=0.02, changed=0.02, other=0.0), dict.fromkeys(SAME, 0.0), "'changed' only; what seeing is worth to one that writes is not shown"),
                                              (dict(home=0.02, changed=0.0, other=0.0), SAME, "not shown to carry over"), (dict(home=0.0, changed=0.02, other=0.02), SAME, "NOT CONFIRMED")])
def test_the_sentence_follows_what_was_planted(form, seeing, says):
    r = W.report(*made(form, seeing))
    assert says in r["conclusion"], r["conclusion"]
    for c in W.CONDITIONS:
        assert abs(r["conditions"][c]["lead of writing over"][Z]["mean"] - form[c]) < 0.004


def test_failed_researchers_count():
    """Two of 64 that do not work at all take the lead's support away: nobody is left out."""
    r = W.report(*made(SAME, SAME, failed=2))
    x = r["claims"]["home: writing against 12 numbers"]
    assert x["verdict"] != "SUPPORTED" and x["median"] > 0.015 and r["conditions"]["home"]["units that end above 0.95"][A] == 2


def test_five_chances_are_paid_for():
    said = [W.test(np.random.default_rng(s).normal(0.0, 0.02, 64))["low"] > 0 for s in range(2000)]
    assert np.mean(said) < 0.012


BROKEN = {"seeds of an earlier look": lambda d, m: [x.__setitem__("seeds", list(range(3000, 3064))) for x in m["who"].values()], "the control observed": lambda d, m: m["who"][B].__setitem__("sees", True), "the older form writes too": lambda d, m: m["who"][Z].__setitem__("write", 47),
          "the control is the researcher": lambda d, m: m["who"][B].__setitem__("checkpoint", "c0"), "one practised less": lambda d, m: m["who"][Z].__setitem__("target_steps", 4), "a spent bank": lambda d, m: m["bank"].__setitem__("kind", "bank_second"),
          "an easier condition": lambda d, m: m["conditions"]["other"].__setitem__("scale", 0.5), "another claim": lambda d, m: m["claims"].popitem(), "another rule": lambda d, m: m["rules"].__setitem__("searched rule", [0.2] * 12), "a condition missing": lambda d, m: d["loss"].pop("other"),
          "one arm on other start weights": lambda d, m: d["draws"]["changed"][B].__setitem__(7, "x"), "one arm not traced": lambda d, m: d["draws"]["changed"].pop("grid 0.01"), "two conditions with the same draws": lambda d, m: d["draws"].__setitem__("other", d["draws"]["changed"]),
          "problems exchanged between units": lambda d, m: d["problems"].reverse(), "a number missing": lambda d, m: d["loss"]["changed"][A][3].__setitem__(4, float("nan")), "numbers of one arm for another": lambda d, m: d["loss"]["changed"].__setitem__(B, d["loss"]["changed"][Z]),
          "a shorter grid": lambda d, m: d["loss"]["home"].pop("grid 0.05"), "other origins": lambda d, m: d["origin"][0].reverse()}
GOOD = {}


@pytest.mark.parametrize("what", list(BROKEN))
def test_broken_records_are_refused(what):
    GOOD.setdefault("x", made(SAME, SAME))
    d, m = copy.deepcopy(GOOD["x"])
    BROKEN[what](d, m)
    d["manifest"] = W.sealed(m)
    with pytest.raises(W.Refused):
        W.report(d, m)


def test_another_manifest_and_a_spent_bank_are_refused(tmp_path, monkeypatch):
    d, m = GOOD.setdefault("x", made(SAME, SAME))
    with pytest.raises(W.Refused, match="another manifest"):
        W.report(dict(d, manifest="z"), m)
    monkeypatch.setattr(W.V, "MANIFESTS", str(tmp_path))
    json.dump(m, open(tmp_path / "confirm_z.json", "w"))
    json.dump({W.BANK: "earlier"}, open(tmp_path / "looks.json", "w"))
    with pytest.raises(W.Refused, match="spent"):
        W.run("z")


def test_the_trace_sees_problem_start_and_minibatches_and_not_the_researcher():
    from swm2.fleet import engine as F, pool as PO, recurse as RC
    from swm2.investigation import rule as R
    pool, usual = PO.Pool("practice", "cpu", torch.float64), F.Targets

    def trace(lr, streams=(("a", 0), ("a", 1)), name="t"):
        log = []
        F.Targets = W.tracing(F, log)
        try:
            RC.evaluate(F.fixed(R.inverse(lr=lr).to(torch.float64)[None].expand(2, -1)), pool, list(streams), "short", 2, 4, name=name)
        finally:
            F.Targets = usual
        return log
    a = trace(1e-3)
    assert len(a) == len(set(a)) == 2 and a == trace(1e-2)
    assert not set(a) & set(trace(1e-3, streams=(("a", 0), ("a", 2)))) and not set(a) & set(trace(1e-3, name="u")) and F.Targets is usual
