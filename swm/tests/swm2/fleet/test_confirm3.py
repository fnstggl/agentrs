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
A, Z, B, O = "writes, sees", "12 numbers, sees", "writes, never saw any", W.ONE


@pytest.fixture(autouse=True)
def rules(monkeypatch):
    monkeypatch.setattr(W.V, "RULES", W.sealed(RULES))


def made(form, seeing, failed=0, seed=0, tuned=0.0, blown=0.0):
    """``form``: {condition: what writing is worth}; ``seeing``: the same for seeing; ``failed``: units whose writing researcher does not work at all;
    ``tuned``: what one factor gives the sightless one in the changed condition; ``blown``: share of problems whose training blows up unless it was seen, and nothing else is won by seeing."""
    r, U, E = np.random.default_rng(seed), W.UNITS, W.EACH
    ids, org = np.random.default_rng(1).permutation(U * E + 500)[:U * E].reshape(U, E), np.arange(U * E).reshape(U, E) % 22
    who = {k: dict(tag=f"t{i}", **W.V.RECIPE, seeds=list(W.SEEDS), sees=s, write=w, made_by="x", target_steps=5, checkpoint=f"c{i}") for i, (k, (s, w)) in enumerate(W.WHO.items())}
    bank = {"kind": W.BANK, "digest": "d", "plan": W.same(ids), "origins": W.same(org), "tables and kinds": 22, "units": U, "each": E}
    m = W.plain(dict(rules=RULES, bank=bank, files=dict.fromkeys(W.FILES, "f"), engine="e", who=who, arms=W.ARMS, grid=W.GRID, conditions=W.CONDITIONS, sets=W.SETS, claims=W.CLAIMS, factors=dict(home=1.0, changed=0.3, other=0.5), **{"factors from": {"run": "w"}}))
    loss, draws = {}, {}
    for c in W.CONDITIONS:
        base, unit = r.uniform(0.6, 0.95, (U, E)), lambda: r.normal(0, 0.006, (U, 1))
        n = lambda x: (base + x + unit() + r.normal(0, 0.03, (U, E))).round(5)
        loss[c] = {A: n(0), Z: n(form[c]), B: n(seeing[c]), "searched rule": n(form[c] + 0.012), **{f"grid {x}": n(0.05) for x in W.GRID}}
        if blown:
            loss[c][B] = np.where(r.random((U, E)) < blown, 1.5, loss[c][A] + r.normal(0, 0.001, (U, E))).round(5)
            loss[c][A] = np.where(loss[c][B] == 1.5, 1.2, loss[c][A]).round(5)
        loss[c][O] = loss[c][B] if c == "home" else (loss[c][B] - tuned * (c == "changed") + r.normal(0, 0.002, (U, E))).round(5)
        loss[c][A][:failed] = 1.0 + r.normal(0, 0.001, (failed, E)).round(5)
        loss[c] = {k: v.tolist() for k, v in loss[c].items()}
        draws[c] = {k: [f"{c}{i}" for i in range(96)] for k in loss[c]}
    return dict(manifest=W.sealed(m), problems=ids.tolist(), origin=org.tolist(), names=[str(i) for i in range(22)], loss=loss, draws=draws), m


SAME = dict.fromkeys(W.CONDITIONS, 0.02)


@pytest.mark.parametrize("form,seeing,says", [(SAME, SAME, "both unfamiliar conditions; in the changed condition seeing is worth more than one tuned number"), (dict(home=0.02, changed=0.02, other=0.0), dict.fromkeys(SAME, 0.0), "'changed' only; that seeing is worth more than one tuned number is not shown"),
                                              (dict(home=0.02, changed=0.0, other=0.0), SAME, "not shown to carry over"), (dict(home=0.0, changed=0.02, other=0.02), SAME, "NOT CONFIRMED")])
def test_the_sentence_follows_what_was_planted(form, seeing, says):
    r = W.report(*made(form, seeing))
    assert says in r["conclusion"], r["conclusion"]
    for c in W.CONDITIONS:
        assert abs(r["conditions"][c]["lead of writing over"][Z]["mean"] - form[c]) < 0.004


def test_seeing_gets_no_credit_for_what_one_number_does():
    r = W.report(*made(SAME, SAME, tuned=0.02))
    assert "more than one tuned number is not shown" in r["conclusion"] and r["conditions"]["changed"]["lead of writing over"][B]["verdict"] == "SUPPORTED"


def test_a_worth_that_only_prevents_bad_endings_is_said_to_do_so():
    """The independent check of r2: the mean was above 0 because trainings that ended worse than they started ended a little less badly."""
    r = W.report(*made(SAME, SAME, blown=0.1))
    x = r["claims"]["changed: seeing against the sightless one with its best constant factor"]
    assert x["verdict"] == "SUPPORTED" and not x["bad endings capped at the start"]["low"] > 0 and "rest on trainings that end worse" in r["conclusion"] and "changed: seeing" in r["conclusion"].split("no gain")[1]
    assert "rest on trainings" not in W.report(*made(SAME, SAME))["conclusion"]


def test_failed_researchers_count():
    """Two of 64 that do not work at all take the lead's support away: nobody is left out."""
    r = W.report(*made(SAME, SAME, failed=2))
    x = r["claims"]["home: writing against 12 numbers"]
    assert x["verdict"] != "SUPPORTED" and x["median"] > 0.015 and r["conditions"]["home"]["units that end above 0.95"][A] == 2


def test_five_chances_are_paid_for():
    said = [W.test(np.random.default_rng(s).normal(0.0, 0.02, 64))["low"] > 0 for s in range(2000)]
    assert np.mean(said) < 0.012


BROKEN = {"no factor for a condition": lambda d, m: m["factors"].pop("other"), "a factor that was not applied": lambda d, m: d["loss"]["changed"].__setitem__(O, copy.deepcopy(d["loss"]["changed"][B])),
          "a factor nobody registered": lambda d, m: m["factors"].__setitem__("home", 0.3), "seeds of an earlier look": lambda d, m: [x.__setitem__("seeds", list(range(3000, 3064))) for x in m["who"].values()], "the control observed": lambda d, m: m["who"][B].__setitem__("sees", True), "the older form writes too": lambda d, m: m["who"][Z].__setitem__("write", 47),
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
