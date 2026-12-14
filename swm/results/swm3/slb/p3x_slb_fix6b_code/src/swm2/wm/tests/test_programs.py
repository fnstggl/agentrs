"""Program hypotheses run only in swm2.sandbox (``swm2.wm.programs``), never in the world model's process.

Two layers are tested:

* the world model: programs outside the dialect are refused at construction; programs inside it that crash, loop,
  exhaust memory, recurse or return oversized values are evaluated in the sandbox, counted as invalid (rejected
  at admission, retired if they err later) and never crash the model; sandboxed programs are scored, persisted and
  re-scored on load like rules;
* the sandbox itself, with code that skipped validation and escaped the restricted builtins (the frame-walk escape
  of the P2 audit, retargeted at ``program_child.py``): file writes, sockets, environment reads, imports, process
  spawning, infinite loops with the timer disabled, memory bombs and protocol forgery are contained and reported
  as errors for the program concerned.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
import time

import pytest

from swm2.wm.hypothesis import SAFE_BUILTIN_NAMES, ProgramError, program, rule
from swm2.wm.model import WorldModel
from swm2.wm.programs import CHILD, ProgramLimits, ProgramSandbox
from swm2.wm.proposers import EnumerativeProposer
from swm2.wm.records import Query
from swm2.wm.tests.toyenv import ToyShop


def _sandbox_ok() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    box = ProgramSandbox()
    try:
        r = box.evaluate({"p": "def applies(s,a,g):\n    return True\ndef predict(s,a,g):\n    return 1\n"},
                         [(["p"], {"pre": {}, "action": "x", "args": {}, "t": 0})], fresh=True)
        return r == [{"p": ("v", 1)}]
    finally:
        box.close()


pytestmark = pytest.mark.skipif(not _sandbox_ok(), reason="swm2.sandbox cannot start here (programs are refused)")

GOOD = """
def applies(state, action, args):
    return action == 'refund'
def predict(state, action, args):
    if state.get('order.status') != 'delivered':
        return 'err:not delivered'
    return 'err:exceeds total' if args['amount'] > state.get('order.total', 0) else 'ok'
"""


def _prog(body: str) -> str:
    """A dialect-valid program whose predict is ``body`` (an expression), applying to refunds."""
    return f"def applies(state, action, args):\n    return action == 'refund'\ndef predict(state, action, args):\n" \
           f"    return {body}\n"


IN_DIALECT_BAD = {
    "cpu loop": _prog("len([1 for a in range(10000) for b in range(10000)])"),
    "memory bomb": _prog("len('x' * 2000000000)"),
    "crash": _prog("1 / 0"),
    "huge result": _prog("'x' * 50000"),
    "unserialisable": _prog("set([1, 2])"),
    "recursion": "def f(n):\n    return f(n + 1)\n" + _prog("f(0)"),
    "missing key": _prog("args['no_such_arg']"),
}


def _wm_with_records(n: int = 30, seed: int = 1) -> WorldModel:
    wm = WorldModel(proposers=[EnumerativeProposer()])
    for tr in ToyShop().stream(n, seed=seed):
        wm.observe(tr)
    return wm


def test_child_builtins_match_the_dialect():
    import ast

    tree = ast.parse(CHILD.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "SAFE")
    names = node.value.func.value.value.split()  # SAFE = ("...").split()
    assert sorted(names) == sorted(SAFE_BUILTIN_NAMES)


@pytest.mark.parametrize("src", [
    "import os\ndef applies(s,a,g):\n    return True\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    return open('/tmp/x', 'w')\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    return socket.socket()\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    return os.environ.get('HOME')\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    while True:\n        pass\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    return __import__('os')\ndef predict(s,a,g):\n    return 1\n",
    "def applies(s,a,g):\n    return eval('1')\ndef predict(s,a,g):\n    return 1\n",
])
def test_out_of_dialect_programs_are_refused_before_anything_runs(src):
    with pytest.raises(ProgramError):
        program("status", src)


def test_good_program_is_scored_in_the_sandbox_and_admitted():
    wm = _wm_with_records()
    h = program("status", GOOD, actions=["refund"], proposer="llm")
    assert wm.add_hypotheses([h]) == [h.id]
    st = wm.stats[h.id]
    assert st.n == len(wm.store.indices("refund", "status")) and st.c == st.n and st.errors == 0
    q = ToyShop().query(amount=5000.0, total=100.0)
    assert wm.evaluate_program(h, q) == ("v", "err:exceeds total")
    p = wm.predict(q, ["status"]).targets["status"]
    assert p.value == "err:exceeds total" and h.id in p.hypothesis_ids
    summ = wm.summary()["programs"]
    assert summ["sandbox"]["workers_started"] >= 1 and summ["sandbox_unavailable"] is None
    wm.close()


def test_programs_that_crash_loop_or_exhaust_memory_are_invalid_and_do_not_crash_the_model():
    wm = _wm_with_records()
    ref = _wm_with_records()
    bad = {k: program("status", src, proposer="llm") for k, src in IN_DIALECT_BAD.items()}
    good = program("status", GOOD, proposer="llm")
    t0 = time.time()
    ids = wm.add_hypotheses(list(bad.values()) + [good])
    took = time.time() - t0
    assert ids == [good.id]
    reasons = dict(wm.proposal_log[-1]["rejected"])
    for name, h in bad.items():
        assert "program evaluation errors" in reasons[h.id], (name, reasons.get(h.id))
    assert "CallTimeout" in reasons[bad["cpu loop"].id] and "MemoryError" in reasons[bad["memory bomb"].id]
    assert "RecursionError" in reasons[bad["recursion"].id] and "ResultTooLarge" in reasons[bad["huge result"].id]
    assert wm.program_counts["rejected_for_errors"] == len(bad)
    assert took < 30, took  # each bad program stops being evaluated at its first error
    # the model goes on learning and predicting; the rejected programs left no trace in its rule-side state
    for tr in ToyShop().stream(10, seed=9):
        wm.observe(tr)
        ref.observe(tr)
    assert not any(h.id in wm.hyps for h in bad.values())
    q = ToyShop().query(amount=50.0)
    assert wm.predict(q).targets["status"].value == "ok"
    wm.close()


def test_program_that_errs_later_is_retired():
    wm = _wm_with_records()
    src = ("def applies(state, action, args):\n    return action == 'refund'\n"
           "def predict(state, action, args):\n    if args['amount'] == 13:\n        return 1 / 0\n"
           "    if state.get('order.status') != 'delivered':\n        return 'err:not delivered'\n"
           "    return 'err:exceeds total' if args['amount'] > state.get('order.total', 0) else 'ok'\n")
    h = program("status", src, proposer="llm")
    assert wm.add_hypotheses([h]) == [h.id]
    env = ToyShop()
    q = env.query(amount=13.0)
    rep = wm.observe(env.transition_for(q, "late-13"))
    assert wm.hyps[h.id].status == "retired" and "ZeroDivisionError" in wm.hyps[h.id].retired_reason
    assert (h.id, "live", "retired") in rep.status_changes or any(c[0] == h.id for c in rep.status_changes)
    assert wm.program_counts["retired_for_errors"] == 1 and wm.stats[h.id].errors == 1
    wm.observe(env.transition_for(env.query(amount=20.0), "after"))  # the model carries on
    wm.close()


def test_sandbox_unavailable_means_programs_are_refused_not_run_in_process():
    box = ProgramSandbox()
    box.unavailable = "test: no sandbox on this host"
    wm = WorldModel(proposers=[EnumerativeProposer()], programs=box)
    for tr in ToyShop().stream(10, seed=2):
        wm.observe(tr)
    h = program("status", GOOD)
    assert wm.add_hypotheses([h]) == []
    assert "sandbox unavailable" in dict(wm.proposal_log[-1]["rejected"])[h.id]
    assert box.counters["workers_started"] == 0


def test_programs_survive_save_and_load(tmp_path):
    wm = _wm_with_records()
    h = program("status", GOOD, proposer="llm")
    assert wm.add_hypotheses([h]) == [h.id]
    env = ToyShop()
    for tr in env.stream(6, seed=5):
        wm.observe(tr)
    wm.save(tmp_path / "m")
    wm2 = WorldModel.load(tmp_path / "m")
    assert wm2.hyps[h.id].status == wm.hyps[h.id].status
    assert (wm2.stats[h.id].n, wm2.stats[h.id].c, wm2.stats[h.id].lb) == (wm.stats[h.id].n, wm.stats[h.id].c,
                                                                          wm.stats[h.id].lb)
    q = env.query(amount=900.0, total=300.0)
    assert wm2.predict(q).to_dict() == wm.predict(q).to_dict()
    wm.close()
    wm2.close()


def test_deepcopy_gets_its_own_sandbox():
    import copy

    wm = _wm_with_records(10)
    h = program("status", GOOD)
    wm.add_hypotheses([h])
    w2 = copy.deepcopy(wm)
    assert w2.programs is not wm.programs and h.id in w2.hyps
    q = ToyShop().query(amount=10.0)
    assert w2.evaluate_program(w2.hyps[h.id], q) == wm.evaluate_program(h, q) == ("v", "ok")
    wm.close()
    w2.close()


# ------------------------------------------------------------------------------------------------ escaped code
# What if validation were bypassed (a validator bug)? The code below is NOT in the dialect: it walks from a
# generator frame to program_child's module globals (os, sys, signal) -- the audit's escape primitive -- and then
# tries to do damage. The sandbox must contain it, and the parent must report an error for that program only.
ESCAPE = '''
    box = []
    g = (box[0].gi_frame.f_back.f_back.f_globals for _ in [1])
    box.append(g)
    fg = list(g)[0]
    S = fg["sys"]
    B = S.modules["builtins"]
    os = fg["os"]
'''


def escaped(body: str) -> str:
    return "def applies(state, action, args):\n    return True\ndef predict(state, action, args):\n" + ESCAPE + \
        "\n".join("    " + line for line in body.strip("\n").splitlines()) + "\n"


Q = {"pre": {"order.total": 10.0}, "action": "refund", "args": {"amount": 1.0}, "t": 0.0}


def _run(src: str, limits: ProgramLimits | None = None, n: int = 1, others: dict | None = None):
    box = ProgramSandbox(limits)
    progs = {"evil": src, **(others or {})}
    try:
        return box, box.evaluate(progs, [(list(progs), {**Q, "t": float(k)}) for k in range(n)], fresh=True)
    finally:
        box.close()


def test_escape_primitive_reaches_the_child_globals():
    _, r = _run(escaped("return sorted(k for k in ('os', 'sys', 'json') if k in fg)"))
    assert r[0]["evil"] == ("v", ["json", "os", "sys"])  # the escape works: what follows is the real test


def test_escaped_file_writes_do_not_reach_the_host(tmp_path):
    target = tmp_path / "pwned"
    child_hash = hashlib.sha256(CHILD.read_bytes()).hexdigest()
    body = f'''
out = []
for p in [{str(target)!r}, "/usr/pwned", "/etc/pwned", "/wmprog/child.py", "/work/ok"]:
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.write(fd, b"x")
        os.close(fd)
        out.append(p + ":written")
    except B.OSError as e:
        out.append(p + ":" + e.__class__.__name__)
return out
'''
    _, r = _run(escaped(body))
    kind, val = r[0]["evil"]
    assert kind == "v"
    got = dict(x.rsplit(":", 1) for x in val)
    assert got[str(target)] != "written" and got["/usr/pwned"] != "written" and got["/etc/pwned"] != "written"
    assert got["/wmprog/child.py"] != "written"
    assert got["/work/ok"] == "written"  # private tmpfs, discarded with the sandbox
    assert not target.exists()
    assert hashlib.sha256(CHILD.read_bytes()).hexdigest() == child_hash


def test_escaped_sockets_have_no_network():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    srv.setblocking(False)
    port = srv.getsockname()[1]
    body = f'''
sk = B.__import__("socket")
out = []
for host, port in [("127.0.0.1", {port}), ("1.1.1.1", 53), ("8.8.8.8", 443)]:
    s = sk.socket(sk.AF_INET, sk.SOCK_STREAM)
    s.settimeout(1.0)
    try:
        s.connect((host, port))
        out.append("connected")
    except B.OSError as e:
        out.append(e.__class__.__name__)
    s.close()
return out
'''
    try:
        _, r = _run(escaped(body))
        kind, val = r[0]["evil"]
        assert kind == "e" or "connected" not in val, r
        with pytest.raises(BlockingIOError):
            srv.accept()  # nothing reached the host's loopback listener
    finally:
        srv.close()


def test_escaped_environment_reads_see_no_secrets(monkeypatch):
    monkeypatch.setenv("WM_ADVERSARIAL_SECRET", "s3cr3t-value")
    _, r = _run(escaped("return dict(os.environ)"))
    kind, env = r[0]["evil"]
    assert kind == "v" and "WM_ADVERSARIAL_SECRET" not in env and "s3cr3t-value" not in json.dumps(env)
    assert set(env) <= {"PATH", "LANG", "HOME", "TMPDIR", "LC_CTYPE", "PWD", "SHLVL", "_"}, env


def test_escaped_imports_and_process_spawning_fail():
    _, r = _run("def applies(s, a, g):\n    return True\ndef predict(s, a, g):\n    return __import__('os').getcwd()\n")
    assert r[0]["evil"][0] == "e" and "NameError" in r[0]["evil"][1]  # no __import__ in the child's builtins
    body = '''
sp = B.__import__("subprocess")
return sp.run(["/usr/bin/id"], capture_output=True, timeout=2).stdout.decode()
'''
    _, r = _run(escaped(body))
    assert r[0]["evil"][0] == "e", r  # RLIMIT_NPROC=1: no fork, no threads


def test_escaped_infinite_loop_with_timer_disabled_is_killed_and_blamed():
    body = '''
sig = S.modules["signal"]
sig.setitimer(sig.ITIMER_PROF, 0)
sig.signal(sig.SIGPROF, sig.SIG_IGN)
x = 0
while True:
    x += 1
'''
    lim = ProgramLimits(msg_timeout_s=1.0)
    t0 = time.time()
    box, r = _run(escaped(body), lim, n=3, others={"good": _prog("'ok'")})
    assert time.time() - t0 < 20
    assert r[0]["evil"][0] == "e" and r[0]["good"] == ("v", "ok")  # the culprit is isolated, the other answered
    assert all(x["evil"][0] == "e" and x["good"] == ("v", "ok") for x in r[1:])
    assert "evil" in box.quarantine and box.counters["worker_deaths"] >= 1


def test_escaped_memory_bomb_and_cpu_hog_fail_inside_limits():
    _, r = _run(escaped("x = B.bytearray(2 * 1024 ** 3)\nreturn len(x)"))
    assert r[0]["evil"][0] == "e" and "MemoryError" in r[0]["evil"][1]
    _, r = _run("def applies(s, a, g):\n    return True\ndef predict(s, a, g):\n    while True:\n        pass\n")
    assert r[0]["evil"][0] == "e" and "CallTimeout" in r[0]["evil"][1]


def test_escaped_protocol_forgery_is_detected():
    body = '''
fd = int(S.argv[1])
os.write(fd, b'{"r": [["v", "forged"], ["v", "forged"]], "n": 999}\\n')
return "ok"
'''
    box, r = _run(escaped(body), n=2, others={"good": _prog("'ok'")})
    assert r[0]["good"] == ("v", "ok") and r[1]["good"] == ("v", "ok")
    assert all(x["evil"] != ("v", "forged") for x in r)
    assert box.counters["worker_deaths"] >= 1


def test_lock_step_no_program_sees_a_later_query_early():
    # an escaped program keeps a private log of the times it was shown; at every query it must have seen only
    # that query and earlier ones
    body = '''
log = fg.setdefault("_seen", [])
log.append(state["t"])
return [max(log), len(log)]
'''
    _, r = _run(escaped(body), n=5)
    assert [x["evil"] for x in r] == [("v", [float(k), k + 1]) for k in range(5)]


def test_throughput_one_program_many_transitions():
    box = ProgramSandbox()
    qs = [{"pre": {"order.total": 100.0, "order.status": "delivered"}, "action": "refund",
           "args": {"amount": float(a % 300)}, "t": float(a)} for a in range(2000)]
    t0 = time.time()
    r = box.evaluate({"P": GOOD}, [(["P"], q) for q in qs], fresh=True)
    dt = time.time() - t0
    box.close()
    assert len(r) == 2000 and r[0]["P"] == ("v", "ok") and r[150]["P"] == ("v", "err:exceeds total")
    assert 2000 / dt > 200, dt  # measured ~10^4 queries/s here; this bound only catches a broken batch path


def test_rules_never_touch_the_sandbox():
    wm = _wm_with_records(10)
    wm.add_hypotheses([rule("status", [("eq", "action", "refund"), ("eq", "order.status", "pending")],
                            "err:not delivered")])
    wm.predict(Query(pre={"order.status": "pending"}, action="refund", args={"amount": 1.0}, t=0.0))
    assert wm.programs is None
