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


class Stop(Exception):
    pass


def turn(J, monkeypatch, rounds=1):
    """The runner for some rounds, without a card."""
    left = [rounds]

    def sleep(_):
        left[0] -= 1
        if left[0] <= 0:
            raise Stop
    monkeypatch.setattr(J, "smi", lambda q: ["40000"] if "free" in q else [] if "apps" in q else ["1,2,3"])
    monkeypatch.setattr(J, "share", lambda on: None)
    monkeypatch.setattr(J.time, "sleep", sleep)
    with pytest.raises(Stop):
        J.run()
    return json.load(open(J.FILE))


def gone():
    p = subprocess.Popen([sys.executable, "-c", ""])
    p.wait()
    return p.pid


def adopted(J, tmp_path, **more):
    (tmp_path / "log_a.txt").write_text("step 300 of 512\n")
    with J.Book() as b:
        b["a"] = dict(gb=1.0, after=[], cmd=["x.py"], state="running", filler=False, pid=gone(), start=0, seen=0, log=str(tmp_path / "log_a.txt"), **more)
        b["next"] = dict(gb=1.0, after=["a"], cmd=["-c", ""], state="waiting", filler=False)


def test_an_adopted_job_with_a_quiet_log_is_not_done(J, tmp_path, monkeypatch, capsys):
    """R000025/F72."""
    note = tmp_path / "end.json"
    for text in (None, "{", json.dumps({"attempt": "a@1", "code": 0})):                      # nothing, a torn note, the note of an earlier attempt
        if text is not None:
            note.write_text(text)
        adopted(J, tmp_path, attempt="a@2", end_note=str(note))
        q = turn(J, monkeypatch)
        out = capsys.readouterr().out
        assert q["a"]["state"] == "unresolved" and q["next"]["state"] == "waiting" and " done " not in out and "started" not in out
    with J.Book() as b:
        for bad in (("a", "done", " "), ("a", "fine", "x"), ("next", "done", "x")):
            with pytest.raises(SystemExit):
                J.settle(b, *bad)
        J.settle(b, "a", "failed", "no record")
    assert turn(J, monkeypatch)["next"]["state"] == "blocked"


def test_the_note_of_this_attempt_releases_the_next_job_once(J, tmp_path, monkeypatch, capsys):
    note = tmp_path / "end.json"
    note.write_text(json.dumps({"attempt": "a@2", "code": 0}))
    adopted(J, tmp_path, attempt="a@2", end_note=str(note))
    q = turn(J, monkeypatch, 3)
    out = capsys.readouterr().out
    assert q["a"]["state"] == "done" and out.count("next started") == 1


def test_a_job_writes_its_exit_code_and_a_killed_one_does_not(J, tmp_path):
    import signal
    import time
    env = dict(os.environ, FLEET_RUNS=str(tmp_path))
    go = lambda name, code: subprocess.Popen([sys.executable, os.path.join(HERE, "jobs.py"), "child", str(tmp_path / name), name, "--", "-c", code], env=env, start_new_session=True)
    assert go("good", "pass").wait() == 0 and J.ended({"end_note": str(tmp_path / "good"), "attempt": "good"}) == 0
    assert go("bad", "raise SystemExit(3)").wait() == 3 and J.ended({"end_note": str(tmp_path / "bad"), "attempt": "bad"}) == 3
    assert J.ended({"end_note": str(tmp_path / "good"), "attempt": "other"}) is None
    p = go("killed", "import time; print(1, flush=True); time.sleep(60)")
    time.sleep(1.5)
    os.killpg(p.pid, signal.SIGKILL)
    p.wait()
    assert J.ended({"end_note": str(tmp_path / "killed"), "attempt": "killed"}) is None


def test_exit_code_zero_without_the_new_whole_record_releases_nobody(J, tmp_path, monkeypatch, capsys):
    """R000026/F72: missing, torn, unfinished and older records hold the next job; the finished one of this attempt lets it go once."""
    import time
    note, rec, start = tmp_path / "end.json", tmp_path / "prepare_x.json", time.time() - 100
    note.write_text(json.dumps({"attempt": "a@2", "code": 0}))
    whole = json.dumps({"rows": [1, 2], "marks": {"64": {"young": [1, 2]}, "128": {"young": [1, 2]}}})
    part = json.dumps({"rows": [1, 2], "marks": {"64": {"young": [1, 2]}}})
    for text, when in ((None, 0), (whole[:-5], 1), (part, 1), (whole, -1)):
        if text is not None:
            rec.write_text(text)
            os.utime(rec, (start + 50 * when,) * 2)
        adopted(J, tmp_path, attempt="a@2", end_note=str(note))
        with J.Book() as b:
            b["a"].update(cmd=["prepare.py", "x", "wide", "48", "0.5", "128", "1e-2", "300"], start=start)
        q = turn(J, monkeypatch)
        assert q["a"]["state"] == "unresolved" and q["a"]["wrong"] and q["next"]["state"] == "waiting", (text, q["a"])
    with J.Book() as b:
        with pytest.raises(SystemExit):
            J.settle(b, "a", "done", "looks good")
    os.utime(rec, (start + 50,) * 2)
    adopted(J, tmp_path, attempt="a@2", end_note=str(note))
    with J.Book() as b:
        b["a"].update(cmd=["prepare.py", "x", "wide", "48", "0.5", "128", "1e-2", "300"], start=start)
    q = turn(J, monkeypatch, 3)
    assert q["a"]["state"] == "done" and len(q["a"]["records"]["prepare_x"]) == 16 and capsys.readouterr().out.count("next started") == 1


def test_records_of_jobs_that_ended_are_recognised(tmp_path):
    import outputs as O
    assert O.expected(["why.py", "a"]) is None and O.made(["why.py", "a"], 0, str(tmp_path)) == ({}, None)
    two = O.expected(["together.py", "prepare_a: prepare.py a wide 48 0.5 256 1e-2 16", "learn_b: learn.py 48 wide 256 b 0.3 0.1"])
    assert [n for n, _ in two] == ["prepare_a", "learn_wide_48_b"]
    assert O.expected(["together.py", "x: why.py a", "prepare_a: prepare.py a wide 48 0.5 256 1e-2 16"]) is None

