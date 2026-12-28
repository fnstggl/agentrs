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
        assert b["d"] == {"gb": 2.5, "after": ["a"], "cmd": ["x.py"], "state": "waiting", "filler": False, "urgent": False, "alone": False} and [n for n in b if b[n]["state"] == "waiting"][-1] == "e"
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
    note.write_text(json.dumps({"attempt": "a@2", "code": 0, "cmd": ["x.py"], "before": {}, "after": {}}))
    adopted(J, tmp_path, attempt="a@2", end_note=str(note))
    q = turn(J, monkeypatch, 3)
    out = capsys.readouterr().out
    assert q["a"]["state"] == "done" and out.count("next started") == 1


def test_a_job_writes_its_exit_code_and_a_killed_one_does_not(J, tmp_path):
    import signal
    import time
    env = dict(os.environ, FLEET_RUNS=str(tmp_path))
    go = lambda name, code: subprocess.Popen([sys.executable, os.path.join(HERE, "jobs.py"), "child", str(tmp_path / name), name, "--", "-c", code], env=env, start_new_session=True)
    end = lambda name, attempt: (J.ended({"end_note": str(tmp_path / name), "attempt": attempt}) or {}).get("code")
    assert go("good", "pass").wait() == 0 and end("good", "good") == 0
    assert go("bad", "raise SystemExit(3)").wait() == 3 and end("bad", "bad") == 3
    assert end("good", "other") is None
    p = go("killed", "import time; print(1, flush=True); time.sleep(60)")
    time.sleep(1.5)
    os.killpg(p.pid, signal.SIGKILL)
    p.wait()
    assert end("killed", "killed") is None


ASKED = ["prepare.py", "x", "wide", "48", "0.5", "128", "1e-2", "300"]


def record(steps=128, planned=128, rows=64, **more):
    marks = {str(a): {k: [1.0] * rows for k in ("young", "mature", "networks")} for a in (64, steps)}
    return json.dumps(dict(dict(rows=[[0.01, 300 + i] for i in range(rows)], planned=planned, family="wide", width=48, deep=0.5, each=1, marks=marks), **more))


def test_only_the_files_that_this_attempt_wrote_release_the_next_job(J, tmp_path, monkeypatch, capsys):
    """R000026/F72 and R000027/F72: missing, torn, unfinished, older (whatever its time stamp), of another command, without weights, exchanged after the end."""
    import outputs as O
    note, rec, pt = tmp_path / "end.json", tmp_path / "prepare_x.json", tmp_path / "prepare_x.pt"

    def attempt(before, after, swap=lambda: None, cmd=ASKED):
        for f, x in zip((rec, pt), before):
            f.unlink(missing_ok=True)
            if x is not None:
                f.write_text(x)
        b = O.digests(ASKED, str(tmp_path))
        for f, x in zip((rec, pt), after):
            if x is not None:
                f.write_text(x)
                os.utime(f)
        note.write_text(json.dumps({"attempt": "a@2", "code": 0, "cmd": cmd, "before": b, "after": O.digests(ASKED, str(tmp_path))}))
        swap()
        adopted(J, tmp_path, attempt="a@2", end_note=str(note))
        with J.Book() as book:
            book["a"]["cmd"] = ASKED
        q = turn(J, monkeypatch, 3)
        return q, capsys.readouterr().out.count("next started")
    whole = record()
    bad = {"missing": ((None, None), (None, None)), "torn": ((None, None), (whole[:-9], "w")), "older, only the time is new": ((whole, "w"), (whole, "w")), "half way of a longer run": ((None, None), (record(planned=256), "w")),
           "no marks": ((None, None), (record(marks={"128": {}}), "w")), "two rows": ((None, None), (record(rows=2), "w")), "no weights": ((None, None), (whole, None)), "weights of before": ((None, "w"), (whole, "w")), "other width": ((None, None), (record(width=24), "w"))}
    for name, (b, a) in bad.items():
        q, n = attempt(b, a)
        assert q["a"]["state"] == "unresolved" and q["a"]["wrong"] and n == 0, (name, q["a"])
        with J.Book() as book, pytest.raises(SystemExit):
            J.settle(book, "a", "done", "looks good")
    for swap, cmd in ((lambda: pt.write_text("other"), ASKED), (pt.unlink, ASKED), (lambda: None, [*ASKED, "end=0"])):
        q, n = attempt((None, None), (whole, "w"), swap, cmd)
        assert q["a"]["state"] == "unresolved" and n == 0
    q, n = attempt((record(steps=64), "old"), (whole, "w"))
    assert q["a"]["state"] == "done" and n == 1 and len(q["a"]["records"]["prepare_x.pt"]) == 16


def test_what_is_exchanged_after_acceptance_holds_the_next_job(J, tmp_path, monkeypatch, capsys):
    import outputs as O
    (tmp_path / "prepare_x.json").write_text(record())
    (tmp_path / "prepare_x.pt").write_text("w")
    with J.Book() as b:
        b["a"] = dict(gb=1.0, after=[], cmd=ASKED, state="done", filler=False, records=O.digests(ASKED, str(tmp_path)))
        b["next"] = dict(gb=1.0, after=["a"], cmd=["-c", ""], state="waiting", filler=False)
    (tmp_path / "prepare_x.pt").write_text("other")
    q = turn(J, monkeypatch, 2)
    assert q["next"]["state"] == "waiting" and q["next"]["held"] == ["prepare_x.pt"] and capsys.readouterr().out.count("changed since") == 1
    (tmp_path / "prepare_x.pt").write_text("w")
    turn(J, monkeypatch, 2)
    assert "next started" in capsys.readouterr().out


def test_records_of_jobs_that_ended_are_recognised(tmp_path):
    import outputs as O
    assert O.expected(["why.py", "a"]) is None and O.made(["why.py", "a"], str(tmp_path)) == ({}, None)
    two = ["together.py", "prepare_a: prepare.py a wide 48 0.5 256 1e-2 16", "learn_b: learn.py 48 wide 256 b 0.3 0.1"]
    assert O.files(two) == ["prepare_a.json", "prepare_a.pt", "learn_wide_48_b.json", "learn_wide_48_b.pt"]
    assert O.expected(["together.py", "x: why.py a", "prepare_a: prepare.py a wide 48 0.5 256 1e-2 16"]) is None
    rows = [[True, l, s] for l in (3e-3, 1e-2) for s in range(16)]
    d = dict(planned=256, family="wide", width=24, write=47, form="function", rows=rows, weights={"step": 256, "rows": rows}, curve={"256": {"last": {"near": rows, "develop": rows}}})
    test = O.learnt("24 wide 256 cap24 0.3 0.1 write lr3e-3,1e-2 n=16".split())
    assert test(d) and not test(dict(d, write=12)) and not test(dict(d, rows=rows[1:])) and not test(dict(d, form="terms")) and not test(dict(d, weights={"step": 128, "rows": rows}))


def test_only_its_own_receipt_settles_a_new_attempt(J, tmp_path, monkeypatch):
    """R000028/F72: a killed retry over whole files of an earlier run is not done, whatever reason is given; attempts of before receipts have a way of their own."""
    note = tmp_path / "end.json"
    adopted(J, tmp_path, attempt="a@2", end_note=str(note), receipt=J.RECEIPT)
    assert turn(J, monkeypatch)["a"]["state"] == "unresolved"
    for text in (None, "{", json.dumps({"attempt": "a@1", "code": 0, "cmd": ["x.py"], "before": {}, "after": {}}), json.dumps({"attempt": "a@2", "code": 1, "cmd": ["x.py"], "before": {}, "after": {}})):
        if text is not None:
            note.write_text(text)
        for historical in (False, True):
            with J.Book() as b, pytest.raises(SystemExit):
                J.settle(b, "a", "done", "the files are whole", historical)
    note.write_text(json.dumps({"attempt": "a@2", "code": 0, "cmd": ["x.py"], "before": {}, "after": {}}))
    with J.Book() as b:
        J.settle(b, "a", "done", "its note")
        assert b["a"]["state"] == "done" and not b["a"]["legacy"]
    adopted(J, tmp_path, attempt="a@3", end_note=str(tmp_path / "none.json"))
    assert turn(J, monkeypatch)["a"]["state"] == "unresolved"
    with J.Book() as b:
        with pytest.raises(SystemExit):
            J.settle(b, "a", "done", "the files are whole")
        J.settle(b, "a", "done", "reader accepts them", historical=True)
        assert b["a"]["state"] == "done" and b["a"]["legacy"]


def test_what_the_queue_starts_carries_the_version(J, tmp_path, monkeypatch):
    with J.Book() as b:
        b["n"] = dict(gb=1.0, after=[], cmd=["-c", ""], state="waiting", filler=False)
    assert turn(J, monkeypatch, 1)["n"]["receipt"] == J.RECEIPT


def test_nothing_overtakes_an_urgent_job_that_does_not_fit_yet(J, tmp_path, monkeypatch):
    for urgent, state in (("0", "running"), ("1", "waiting")):
        with J.Book() as b:
            b.clear()
            b["big"] = dict(gb=60.0, after=[], cmd=["-c", ""], state="waiting", filler=False)
            b["small"] = dict(gb=1.0, after=[], cmd=["-c", "import time; time.sleep(3)"], state="waiting", filler=False)
            J.change(b, "big", urgent=urgent)
        q = turn(J, monkeypatch, 1)
        assert q["small"]["state"] == state and q["big"]["state"] == "waiting"


def test_a_note_with_nothing_but_the_exit_code_settles_no_new_attempt(J, tmp_path, monkeypatch):
    """R000029/F72: a known program over whole older files; the note names the attempt and code 0, but neither the command nor any digest."""
    import outputs as O
    note = tmp_path / "end.json"
    (tmp_path / "prepare_x.json").write_text(record())
    (tmp_path / "prepare_x.pt").write_bytes(b"old")
    files = O.digests(ASKED, str(tmp_path))
    good = {"attempt": "a@2", "code": 0, "cmd": ASKED, "before": {f: None for f in files}, "after": files}
    for bad in ({k: good[k] for k in ("attempt", "code")}, {k: v for k, v in good.items() if k != "before"}, dict(good, cmd=ASKED[:-1] + ["400"]), dict(good, after={})):
        note.write_text(json.dumps(bad))
        adopted(J, tmp_path, attempt="a@2", end_note=str(note), receipt=J.RECEIPT)
        with J.Book() as b:
            b["a"]["cmd"] = ASKED
        assert turn(J, monkeypatch)["a"]["state"] == "unresolved"
        with J.Book() as b, pytest.raises(SystemExit):
            J.settle(b, "a", "done", "the files are whole")
    note.write_text(json.dumps(good))
    with J.Book() as b:
        J.settle(b, "a", "done", "its note")
        assert b["a"]["state"] == "done" and b["a"]["records"] == files


def test_while_a_job_runs_alone_the_others_sleep_and_nothing_starts(J, tmp_path, monkeypatch):
    """R000031/F75."""
    import time as clock
    state = lambda pid: open(f"/proc/{pid}/stat").read().split()[2]
    p = [subprocess.Popen([sys.executable, "-c", "while True: pass"], start_new_session=True) for _ in range(2)]
    try:
        on = [dict(pid=p[0].pid), dict(pid=p[1].pid, alone=True)]
        assert J.alone(on) and clock.sleep(.3) is None and state(p[0].pid) == "T" and state(p[1].pid) != "T"
        clock.sleep(.5)
        assert not J.alone(on[:1]) and clock.sleep(.3) is None and state(p[0].pid) != "T" and on[0]["slept"] >= .5 and not on[0]["asleep"]
        assert not J.alone(on[:1]) and on[0]["slept"] < 2
    finally:
        for x in p:
            x.kill()
            x.wait()
    with J.Book() as b:
        b["solo"] = dict(gb=1.0, after=[], cmd=["-c", "import time; time.sleep(2)"], state="waiting", filler=False, alone=True)
        b["next"] = dict(gb=1.0, after=[], cmd=["-c", ""], state="waiting", filler=False)
    q = turn(J, monkeypatch, 2)
    assert q["solo"]["state"] == "running" and q["next"]["state"] == "waiting"
