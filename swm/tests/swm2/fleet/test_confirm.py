"""The reader of the confirmation on made-up records: a planted lead is found, and the review's counterexamples (R000007/F21) are refused."""
import copy
import hashlib
import importlib.util
import json
import os

import numpy as np
import pytest

P = os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet", "confirm.py")
spec = importlib.util.spec_from_file_location("confirm", P)
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)


def seal(d, m):
    d["manifest"] = hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()[:16]
    return d, m


def made(lead=0.02, look=0.02, seed=0):
    r, U, E = np.random.default_rng(seed), V.UNITS, V.EACH
    one = dict(tag="a", width=48, seeds=list(range(1000, 1000 + U)), step_size=0.01, sees=True, steps=256, guard=[0.3, 0.1], made_by="x", target_steps=5, checkpoint="c1")
    m = dict(observing=one, blind=dict(one, tag="b", sees=False, checkpoint="c2"), units=U, each=E, arms=list(V.ARMS), grid=list(V.GRID))
    base, n = r.uniform(0.6, 1.0, (U, E)), lambda x: (base + x + r.normal(0, 0.03, (U, E))).tolist()
    ids = np.arange(U * E).reshape(U, E).tolist()
    d = dict(loss=dict(zip(V.ARMS, (n(0), n(0.05), n(lead), n(look), n(lead + 0.02), n(lead)))), grid=[n(lead + 0.02) for _ in V.GRID], grid_rates=list(V.GRID), problems={k: ids for k in (*V.ARMS, *(f"grid {x}" for x in V.GRID))},
             origin=(np.arange(U * E).reshape(U, E) % 20).tolist(), names=[str(i) for i in range(20)])
    return seal(d, m)


def test_finds_the_planted_lead_and_only_that():
    r = V.report(*made())
    assert r["conclusion"].startswith("SUPPORTED") and abs(r["claims"]["researcher against searched rule"]["mean"] - 0.02) < 0.002
    assert r["lead over the searched rule that remains when it sees another training"]["nothing_left"]
    assert V.report(*made(look=0.0))["conclusion"].startswith("a better schedule")
    assert V.report(*made(lead=0.0))["conclusion"].startswith("NOT SUPPORTED")


def alias(d, m):
    m["blind"] = dict(m["observing"])


def masked(d, m):
    m["blind"] = dict(m["observing"], tag="b", sees=True, checkpoint="c2")


BROKEN = {"control is an alias": alias, "control was trained observing": masked, "control practised less": lambda d, m: m["blind"].__setitem__("steps", 128), "a seed twice": lambda d, m: [m[k]["seeds"].__setitem__(1, 1000) for k in ("observing", "blind")],
          "control missing": lambda d, m: (d["loss"].pop("one that never observed"), d["problems"].pop("one that never observed")), "shorter grid": lambda d, m: (d["grid"].pop(), d["grid_rates"].pop()),
          "problems shared by two seeds": lambda d, m: [v.__setitem__(1, v[0][::-1]) for v in d["problems"].values()], "an arm on other problems": lambda d, m: d["problems"].__setitem__("tuned AdamW", d["problems"]["tuned AdamW"][::-1]),
          "fewer problems": lambda d, m: [v.__setitem__(0, v[0][:-1] + v[0][:1]) for v in d["problems"].values()], "number missing": lambda d, m: d["loss"]["searched rule"][3].__setitem__(5, float("nan")),
          "control repeats the researcher": lambda d, m: d["loss"].__setitem__("one that never observed", d["loss"]["researcher"])}


@pytest.mark.parametrize("what", BROKEN)
def test_refuses(what):
    d, m = copy.deepcopy(made())
    BROKEN[what](d, m)
    with pytest.raises(V.Refused):
        V.report(*seal(d, m))


def test_refuses_another_manifest():
    d, m = made()
    m["margin"] = 0.001
    with pytest.raises(V.Refused):
        V.report(d, m)
