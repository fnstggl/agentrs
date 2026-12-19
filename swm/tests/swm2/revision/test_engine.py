"""End-to-end checks of the BMRE engine on small deterministic streams (no experiment code imported)."""
import random

from swm2.revision.engine import BMRE, EngineConfig
from swm2.revision.evidence import Schema
from swm2.revision.experiment_design import Probe
from swm2.revision.hypotheses import fit_calibrated_threshold
from swm2.revision.revision_policy import Policy

SCHEMA = Schema(numeric={"amount": (0.0, 1000.0)}, categorical={"region": ("n", "s", "e", "w"), "flag": ("0", "1")},
                sources=("s0", "s1"))


def stream(kind, seed=0, n=320, w=80):
    r = random.Random(seed)
    rows = []
    for t in range(n):
        x = {"amount": r.uniform(0, 1000), "region": r.choice("nsew"), "flag": "1" if r.random() < 0.08 else "0"}
        thr = 500.0
        if kind == "change" and t >= 180:
            thr = 250.0
        y = int(x["amount"] < thr)
        if kind == "exception" and x["flag"] == "1":
            y = 0
        if r.random() < 0.01:
            y = 1 - y
        rows.append((t, x, y, r.choice(("s0", "s1"))))
    return rows[:w], rows[w:]


def run(kind, probes=(), oracle=None, seed=0):
    init, rest = stream(kind, seed)
    rule = fit_calibrated_threshold([(x, y) for _, x, y, _ in init], "amount", 500.0, 1)
    eng = BMRE(SCHEMA, rule, init, cfg=EngineConfig(probes=bool(probes)), probe_set=list(probes))
    for t, x, y, s in rest:
        eng.predict(x, t)
        eng.observe(t, x, y, s, oracle)
    return eng


def test_stable_stream_commits_nothing():
    eng = run("stable")
    assert eng.commits == []
    assert eng.diagnosis()["cause"] in ("H0", "H6")


def test_exception_is_added_and_parent_kept():
    eng = run("exception")
    d = eng.diagnosis()
    assert d["committed"] and d["cause"].startswith("H2")
    c = eng.commits[0]
    assert c["predicate"] == "flag==1"
    v = eng.registry.get(c["vid"])
    assert v.kind == "exception" and v.parent == "v0"
    assert eng.registry.get("v0").snapshot.key() == "thr[amount<500]"  # the parent rule is unchanged
    # out of the exception the active version still follows the parent rule
    assert eng.predict({"amount": 100.0, "region": "n", "flag": "0", "_id": -1}, 400) > 0.9
    assert eng.predict({"amount": 100.0, "region": "n", "flag": "1", "_id": -2}, 400) < 0.2


def test_change_creates_a_new_version_and_keeps_the_old_one():
    eng = run("change")
    d = eng.diagnosis()
    assert d["committed"] and d["cause"] == "H3"
    assert eng.registry.version_at(100).vid == "v0"
    assert abs(eng.registry.active().snapshot.thr_eff - 250) < 60
    assert 175 <= eng.commits[0]["t0"] <= 200


def test_policy_abstains_when_the_posterior_is_diffuse():
    pol = Policy()
    dec = pol.decide({"H0": 0.2, "H2": 0.2, "H3": 0.2, "H4": 0.2, "H1": 0.2})
    assert dec["action"] == "abstain" and not dec["commit"]
    dec = pol.decide({"H2": 0.95, "H0": 0.05})
    assert dec["action"] == "add_exception" and dec["commit"]
