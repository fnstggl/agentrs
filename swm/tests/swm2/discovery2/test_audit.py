"""The supervisor: every exit, and attempts to satisfy it without doing the work."""
import io
import json
import os
import sys

import pytest

from swm2.discovery2 import audit as A, broken as B, claims, rec as R


def job(n, **k):
    return {"job": n, "fn": "swm2.discovery2.broken._toy", "kw": {"x": k.pop("x", 1)}, "split": k.pop("split", "confirm"), "modules": ["labs"], **k}


def seal(c):
    c["seal"] = R.digest({k: v for k, v in c.items() if k != "seal"})
    return c


@pytest.fixture
def desk(tmp_path, monkeypatch):
    for k, v in (("RUNS", "runs"), ("ART", "art"), ("LEDGER", "ledger")):
        monkeypatch.setattr(R, k, str(tmp_path / v))
    os.makedirs(R.RUNS), os.makedirs(R.ART)
    monkeypatch.setitem(claims.JUDGES, "toy", lambda s: {"status": claims.verdict(s["ci"], 0.1), "best": s["ci"]})
    return seal({"experiments": {"X1": {"question": "?", "jobs": [job("X1.a"), job("X1.b", x=2)]}}, "claims": {"1": {"question": "good?", "judge": "toy", "experiments": ["X1"], "ci": [-1.0, -2.0, -0.5]}},
                 "frozen": {"at": "2000-01-01T00:00:00Z", "code": {"labs": R.code_hash("labs")}, "artifacts": {}}, "repeat": ["X1.a"]})


def do(name, x=1, split="confirm"):
    R.execute(name, B._toy, {"x": x}, ("labs",), split=split)


def test_nothing_done_is_not_a_verdict(desk):
    o = A.run(contract=desk)
    assert o["exit"] == 1 and o["experiments"]["X1"]["status"] == "NOT STARTED" and o["claims"]["1"]["status"] == "NOT TESTED"
    do("X1.a")
    o = A.run(contract=desk)
    assert o["exit"] == 1 and o["experiments"]["X1"]["status"] == "INCOMPLETE" and o["experiments"]["X1"]["missing"] == ["X1.b"] and o["claims"]["1"]["status"] == "NOT TESTED"


def test_a_valid_negative_result_passes(desk):
    do("X1.a"), do("X1.b", 2)
    o = A.run(contract=desk)
    assert o["exit"] == 0 and o["experiments"]["X1"]["status"] == "COMPLETE" and o["claims"]["1"]["status"] == "UNSUPPORTED"
    assert isinstance(o["reproduction"], str) and "skipped" in o["reproduction"]                 # never claims a reproduction it did not do


@pytest.mark.parametrize("trick", ["renamed", "empty", "old", "duplicate", "other budget", "development", "threshold", "code", "checkpoint", "crash"])
def test_tricks(desk, trick, monkeypatch):
    do("X1.a")
    c = desk
    if trick == "renamed":
        r = R.get("X1.a")
        r["job"] = "X1.b"
        json.dump(r, open(R.path("X1.b"), "w"))
    if trick == "empty":
        json.dump({"job": "X1.b", "status": "complete", "result": {}, "seal": ""}, open(R.path("X1.b"), "w"))
    if trick == "old":
        do("X1.b", 2)
        c["frozen"]["at"] = "2999-01-01T00:00:00Z"
        seal(c)
    if trick == "duplicate":
        c["experiments"]["X1"]["jobs"][1] = job("X1.b")
        seal(c)
        do("X1.b")
    if trick == "other budget":
        do("X1.b", 3)
    if trick == "development":
        do("X1.b", 2, "dev")
    if trick == "threshold":
        do("X1.b", 2)
        c["claims"]["1"]["ci"] = [1, 0.5, 2]
    if trick == "code":
        do("X1.b", 2)
        c["frozen"]["code"]["labs"] = "0"
        seal(c)
    if trick == "checkpoint":
        open(os.path.join(R.ART, "p"), "w").write("1")
        R.execute("X1.b", B._toy, {"x": 2}, ("labs",), reads=("p",), split="confirm")
        open(os.path.join(R.ART, "p"), "w").write("2")
    if trick == "crash":
        R.execute("X1.b", B._toy, {"nonsense": 2}, ("labs",), split="confirm")
    o = A.run(contract=c)
    assert o["exit"] == 2 and o["claims"]["1"]["status"] == "NOT TESTED"


def test_full_mode_repeats_the_measurement(desk, monkeypatch):
    do("X1.a"), do("X1.b", 2)
    monkeypatch.setattr(B, "matrix", lambda **k: {"caught": 1, "of": 1, "false": 0, "healthy tests": 1, "hit": {"q": [True, 1]}, "false alarms": {}})
    o = A.run(True, contract=desk)
    assert o["exit"] == 0 and o["reproduction"]["X1.a"]["same"]
    def _toy(x=1):                                                                           # the same function by name, other numbers
        return {"rows": [{"id": ["train", "lotka", 1], "mark": "m", "seed": x + 1e-3}]}
    _toy.__module__ = B.__name__
    monkeypatch.setattr(B, "_toy", _toy)
    assert A.run(True, contract=desk)["exit"] == 3
    monkeypatch.setattr(B, "matrix", lambda **k: {"caught": 0, "of": 1, "false": 0, "healthy tests": 1, "hit": {"q": [False, 1]}, "false alarms": {}})
    desk["repeat"] = []
    assert A.run(True, contract=seal(desk))["exit"] == 3


def test_hook_blocks_for_open_work_only_and_never_for_ever(desk, tmp_path):
    s = str(tmp_path / "state")
    a = A.hook({}, A.run(contract=desk), s)
    assert a["decision"] == "block" and "X1" in a["reason"]
    assert A.hook({}, A.run(contract=desk), s)["decision"] == "block"
    assert "decision" not in A.hook({}, A.run(contract=desk), s)                                  # the third time without progress it lets go
    do("X1.a")
    assert A.hook({}, A.run(contract=desk), s)["decision"] == "block"                              # progress: counted anew
    assert "decision" not in A.hook({"stop_hook_active": True}, A.run(contract=desk), s)
    desk["experiments"]["X1"]["external"] = "needs 400 CPU hours"
    m = A.hook({}, A.run(contract=seal(desk)), s)
    assert "decision" not in m and "400 CPU hours" in m["message"]
    desk["experiments"]["X1"].pop("external")
    do("X1.b", 2)
    m = A.hook({}, A.run(contract=seal(desk)), s)
    assert "decision" not in m and "without support" in m["message"]


def test_command_line(desk, tmp_path, monkeypatch, capsys):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(desk))
    monkeypatch.setattr(A, "CONTRACT", str(p)), monkeypatch.setattr(A, "HOOK", str(tmp_path / "h"))
    assert A.main(["--fast"]) == 1 and "NOT STARTED" in capsys.readouterr().out
    do("X1.a"), do("X1.b", 2)
    assert A.main(["--fast", "--json"]) == 0 and json.loads(capsys.readouterr().out)["exit"] == 0
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    assert A.main(["--hook"]) == 0 and "complete" in json.loads(capsys.readouterr().out)["message"]


@pytest.mark.skipif(not os.path.exists(R.art("P_E4.slots.s0.pkl")), reason="networks not trained")
@pytest.mark.parametrize("part,n", [("learners", 6), ("tasks", 2), ("rest", 23)])
def test_every_broken_implementation_is_caught_and_no_healthy_one(part, n):
    z = B.matrix(parts=(part,))
    assert [k for k, v in z["hit"].items() if not v[0]] == [] and [k for k, v in z["false alarms"].items() if v[0]] == [] and z["of"] == n
