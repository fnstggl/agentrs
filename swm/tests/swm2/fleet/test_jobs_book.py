import json
import os
import subprocess
import sys

import pytest

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "swm3", "fleet")
sys.path.insert(0, HERE)


@pytest.fixture
def J(tmp_path, monkeypatch):
    monkeypatch.setenv("FLEET_RUNS", str(tmp_path))
    sys.modules.pop("jobs", None)
    import jobs
    yield jobs
    sys.modules.pop("jobs", None)


def book(J, **states):
    with J.Book() as b:
        for n, s in states.items():
            b[n] = {"gb": 1.0, "after": [], "cmd": ["x.py"], "state": s, "filler": False}


def test_order_and_changes(J):
    book(J, a="done", b="waiting", r="running", c="waiting", d="blocked", e="waiting")
    with J.Book() as b:
        J.order(b, ["e", "c"])
    with J.Book() as b:
        assert [n for n in b if b[n]["state"] == "waiting"] == ["e", "c", "b"] and len(b) == 6
        J.order(b, ["e"], front=False)
        J.change(b, "d", state="waiting", after="a", gb="2.5")
        assert b["d"] == {"gb": 2.5, "after": ["a"], "cmd": ["x.py"], "state": "waiting", "filler": False} and [n for n in b if b[n]["state"] == "waiting"][-1] == "e"
        for bad in (("r", dict(state="waiting")), ("b", dict(state="done")), ("b", dict(cmd="y"))):
            with pytest.raises(SystemExit):
                J.change(b, bad[0], **bad[1])
        J.change(b, "r", gb="3")
    with pytest.raises(SystemExit):
        with J.Book() as b:
            b.pop("a")
            J.order(b, ["r"])
    assert "a" in json.load(open(J.FILE))                                                    # what failed left the book as it was


def test_many_writers_lose_nothing(J, tmp_path):
    env = dict(os.environ, FLEET_RUNS=str(tmp_path))
    ps = [subprocess.Popen([sys.executable, os.path.join(HERE, "jobs.py"), "add", f"j{i}", "1", "--", "x.py"], env=env) for i in range(12)]
    assert all(p.wait() == 0 for p in ps) and len(json.load(open(J.FILE))) == 12 and not [f for f in os.listdir(tmp_path) if f.endswith(".tmp")]
