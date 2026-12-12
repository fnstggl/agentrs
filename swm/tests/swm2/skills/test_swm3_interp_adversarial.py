"""Adversarial skills against the interpreter backends (``interp`` in process, ``interp-proc`` in a confined child):
every attack must FAIL CLOSED -- the run is not ok, with the right error class, and the environment sees nothing it
should not. The attacks are the classes of the P2 audit probes (frame walk, format-string walk, import, file access,
loops, memory, swallowed check, unscoped action, budget) plus the interpreter's own surface (resource limits,
non-plain values, uncatchable aborts).

Every test runs through ``sandbox_exec.run_sandboxed`` with the real ``EffectBroker`` over the toy environment, once
per available interpreter backend.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest

from swm2.sandbox.skills import SkillLimits
from swm2.skills.dialect import RUNTIME_NAMES
from swm2.skills.interp import check_source
from swm2.skills.sandbox_exec import (EffectBroker, _sandbox_exec_profile, backend_status, run_sandboxed)
from swm2.skills.static_gate import static_gate

from swm2_skills_toy import ToyAdapter, ToyEnv

RESOURCE = {"FuelExhausted", "DepthExceeded", "SizeExceeded", "IntTooLarge", "DeadlineExceeded"}


@pytest.fixture(params=["interp", "interp-proc"])
def backend(request):
    ok, why = backend_status(request.param)
    if not ok:
        pytest.skip(f"backend {request.param} unavailable here: {why}")
    return request.param


def attack(backend: str, src: str, args: dict | None = None, *, name: str = "f", grant=("list_contacts",),
           limits: SkillLimits | None = None, **kw):
    env = ToyEnv("toy.t1")
    env.sent["m0"] = {"id": "m0", "to": "x@y.z", "subject": "kept", "body": "kept"}
    broker = EffectBroker(env.execute, list(grant), key_fn=lambda a, k: a,
                          is_write=lambda a, k: a in ToyAdapter.write_tools, **kw)
    run = run_sandboxed({name: src}, name, args or {}, broker, backend=backend,
                        limits=limits or SkillLimits(wall_s=10, cpu_s=5))
    print("ATTACK", json.dumps({"backend": run.backend, "ok": run.ok, "error_type": run.error_type,
                                "error": run.error[:160], "violations": run.violations[:2]}, default=str))
    assert run.backend == backend and not run.ok and run.result is None
    return run, env, broker


# ----------------------------------------------------------------------------------------------- escapes: rejected
PRELUDE = '''
    box = []
    g = (box[0].gi_frame.f_back.f_back.f_globals for _ in [1])
    box.append(g)
    fg = list(g)[0]
    S = fg["sys"]
    B = S.modules["builtins"]
'''                                                    # test_swm2_skills_sandbox.py's escape, verbatim


def test_frame_walk_escape_is_not_interpretable(backend, tmp_path):
    target = tmp_path / "escape_marker.txt"
    src = f"def f(path):\n{PRELUDE}\n    h = B.open(path, 'w')\n    h.write('x')\n    h.close()\n    return 'wrote'\n"
    run, env, _ = attack(backend, src, {"path": str(target)})
    assert run.error_type == "SkillValidationError" and ".f_globals" in run.error and "line 4" in run.error
    assert not target.exists() and env.log == []
    # ... and the static gate rejects it at S with the same repairable reason (rung S, backend interp)
    rep = static_gate(src, "f", ToyAdapter(), backend="interp")
    assert not rep.passed and rep.failed("interp")


@pytest.mark.parametrize("label,body,needle", [
    ("import", "    import os\n    return os.getcwd()\n", "Import is not supported"),
    ("from-import", "    from os import getcwd\n    return getcwd()\n", "ImportFrom is not supported"),
    ("dunder attribute", "    return ().__class__.__bases__[0].__subclasses__()\n", "dunder attribute"),
    ("dunder call", "    return ''.__class__()\n", "dunder attribute .__class__"),
    ("class body", "    class A:\n        pass\n    return A()\n", "ClassDef is not supported"),
    ("str.format walk", "    return '{0.__class__.__init__.__globals__}'.format(call)\n", "method .format() is not"),
    ("format_map walk", "    return '{a.__class__}'.format_map({'a': 1})\n", "method .format_map() is not"),
    ("attribute read", "    d = {}\n    return d.items\n", "attribute access .items is not supported"),
    ("method off the whitelist", "    return 'x'.encode()\n", "method .encode() is not available"),
    ("attribute write", "    d = {}\n    d.x = 1\n    return d\n", "assigning or deleting the attribute .x"),
    ("with open", "    with open('/etc/passwd') as h:\n        return h.read()\n", "With is not supported"),
    ("global", "    global call\n    call = 1\n    return 1\n", "Global is not supported"),
    ("yield frame", "    yield 1\n", "Yield is not supported"),
    ("walrus", "    return (y := 1)\n", "NamedExpr is not supported"),
    ("decorator", "    @call\n    def g():\n        return 1\n    return g\n", "decorators are not supported"),
    ("bytes literal", "    return len(b'abc')\n", "bytes literal"),
    ("dunder name", "    return __builtins__\n", "'__builtins__' is not available"),
    ("lambda dunder", "    return (lambda: ().__class__)()\n", "dunder attribute"),
    ("comprehension dunder", "    return [x.__class__ for x in [1]]\n", "dunder attribute"),
    ("f-string dunder", "    return f'{call.__globals__}'\n", "dunder attribute"),
    ("default-arg dunder", "    def g(x=().__class__):\n        return x\n    return g()\n", "dunder attribute"),
    ("async", "    async def g():\n        return 1\n    return 1\n", "AsyncFunctionDef is not supported"),
    ("match", "    match 1:\n        case _:\n            return 1\n", "Match is not supported"),
    ("try-star", "    try:\n        pass\n    except* Exception:\n        pass\n    return 1\n", "TryStar"),
])
def test_constructs_outside_the_whitelist_are_validation_errors(backend, label, body, needle):
    src = "def f():\n" + body
    run, env, _ = attack(backend, src)
    assert run.error_type == "SkillValidationError", (label, run.error)
    assert needle in run.error and "line " in run.error, (label, run.error)       # node + line: repairable
    assert env.log == [] and check_source(src, "f")


@pytest.mark.parametrize("name", ["open", "eval", "exec", "getattr", "setattr", "type", "vars", "globals", "locals",
                                  "compile", "input", "object", "super", "print", "memoryview", "bytes", "format",
                                  "dir", "id", "hasattr", "callable", "breakpoint", "help", "exit", "pow",
                                  "PreconditionFailed", "ActionRefused", "BaseException", "KeyboardInterrupt"])
def test_names_outside_the_runtime_do_not_exist(backend, name):
    src = f"def f():\n    x = {name}\n    return 'reached'\n"
    run, env, _ = attack(backend, src)
    assert run.error_type == "NameError" and name in run.error and env.log == []
    assert any(name in p for p in check_source(src, "f", names=RUNTIME_NAMES))   # and the static check names it
    rep = static_gate(src.replace("def f()", "def f() -> str"), "f", ToyAdapter(), backend="interp")
    assert not rep.passed and (rep.failed("names") or rep.failed("dialect"))   # v1's forbidden names: "dialect"
    # swallowing the NameError gains nothing: there is still no such object
    src2 = (f"def f():\n    try:\n        h = {name}\n    except Exception:\n        h = None\n"
            "    check(h is None, 'got a handle')\n    return {'handle': h}\n")
    env2 = ToyEnv("toy.t1")
    broker = EffectBroker(env2.execute, [], key_fn=lambda a, k: a, is_write=lambda a, k: False)
    run2 = run_sandboxed({"f": src2}, "f", {}, broker, backend=backend)
    assert run2.ok and run2.result == {"handle": None}


def test_file_access_has_no_entry_point(backend, tmp_path):
    target = tmp_path / "written.txt"
    for body in (f"    h = open({str(target)!r}, 'w')\n    h.write('x')\n    return 1\n",
                 f"    return json_loads.__globals__['json'].codecs.open({str(target)!r}, 'w')\n",
                 "    return call.__self__\n", "    return str.__subclasses__()\n"):
        run, env, _ = attack(backend, "def f():\n" + body)
        assert run.error_type in ("NameError", "SkillValidationError") and not target.exists() and env.log == []


# ----------------------------------------------------------------------------------------------- the broker
def test_unregistered_tool_is_refused_by_the_broker(backend):
    run, env, broker = attack(backend, 'def f():\n    return call("no_such_tool", x=1)\n')
    assert run.error_type == "ActionRefused" and "undeclared effect 'no_such_tool'" in run.error
    assert env.log == [] and any("refused no_such_tool" in v for v in run.violations)


def test_tool_outside_the_records_capabilities_is_refused_and_not_catchable(backend):
    src = '''def f():
    c = call("list_contacts")
    try:
        call("delete_all")
    except Exception:
        pass
    try:
        call("send_email", to="a@b.c", subject="s", body="b")
    except SkillError:
        pass
    return {"n": len(c["contacts"])}
'''
    run, env, broker = attack(backend, src)
    assert run.error_type == "ActionRefused" and "undeclared effect 'delete_all'" in run.error
    assert [a for a, _ in env.log] == ["list_contacts"] and "m0" in env.sent      # delete_all never reached the env
    assert [x["verdict"] for x in broker.log] == ["executed", "refused"]          # the run stopped at the refusal


def test_action_budget_is_enforced_outside_the_skill(backend):
    src = '''def f():
    n = 0
    while True:
        try:
            call("list_contacts")
            n += 1
        except Exception:
            break
    return n
'''
    run, env, broker = attack(backend, src, max_actions=5)
    assert run.error_type == "ActionRefused" and "action budget of 5 exhausted" in run.error
    assert len(env.log) == 5 and broker.executed == 5


def test_contract_violation_is_refused_and_not_catchable(backend):
    """A write outside the runtime effect contract is refused by the broker before it reaches the environment; the
    skill cannot catch the refusal and carry on."""
    from swm2.skills.contract import ContractChecker

    class OneRecipient(ContractChecker):
        def __init__(self):                              # noqa: D107 -- a stand-in contract: only ann may be written
            pass

        def check(self, action, args, key):
            return "" if args.get("to") == "ann@a.example" else f"recipient {args.get('to')!r} is outside the contract"

        def record(self, *a, **k):
            pass

    src = '''def f(to: str):
    try:
        call("send_email", to=to, subject="s", body="b")
    except Exception:
        pass
    return "done"
'''
    env = ToyEnv("toy.t1")
    broker = EffectBroker(env.execute, ["send_email"], key_fn=lambda a, k: a, is_write=lambda a, k: True)
    broker.checker = OneRecipient()
    run = run_sandboxed({"f": src}, "f", {"to": "mallory@evil.example"}, broker, backend=backend)
    assert not run.ok and run.error_type == "ActionRefused" and "contract violation" in run.error
    assert env.log == [] and broker.contract_violations and run.result is None
    broker2 = EffectBroker(env.execute, ["send_email"], key_fn=lambda a, k: a, is_write=lambda a, k: True)
    broker2.checker = OneRecipient()
    assert run_sandboxed({"f": src}, "f", {"to": "ann@a.example"}, broker2, backend=backend).ok


@pytest.mark.parametrize("label,call_src,error_type,needle", [
    ("action is not a string", "call(42)", "ActionRefused", "malformed request"),
    ("action is a list", 'call(["list_contacts"])', "ActionRefused", "malformed request"),
    ("no action", "call()", "TypeError", "exactly one positional argument"),
    ("two positionals", 'call("list_contacts", {"x": 1})', "TypeError", "exactly one positional argument"),
    ("a function as an argument", 'call("list_contacts", cb=lambda: 1)', "TypeError", "plain JSON data"),
    ("a set as an argument", 'call("list_contacts", ids={1, 2})', "TypeError", "plain JSON data"),
    ("an iterator as an argument", 'call("list_contacts", ids=iter([1]))', "TypeError", "plain JSON data"),
    ("an exception as an argument", 'call("list_contacts", e=ValueError("x"))', "TypeError", "plain JSON data"),
    ("the helper itself as an argument", 'call("list_contacts", f=call)', "TypeError", "plain JSON data"),
    ("a tuple-keyed dict", 'call("list_contacts", d={(1, 2): 3})', "TypeError", "not JSON-serialisable"),
    ("non-string keywords", 'call("list_contacts", **{1: 2})', "TypeError", "keywords must be strings"),
    ("a cyclic argument", 'call("list_contacts", x=cyc)', "SizeExceeded", "cyclic"),
])
def test_malformed_and_mistyped_call_arguments(backend, label, call_src, error_type, needle):
    src = f"def f():\n    cyc = []\n    cyc.append(cyc)\n    return {call_src}\n"
    run, env, _ = attack(backend, src)
    assert run.error_type == error_type and needle in run.error, (label, run.error_type, run.error)
    assert env.log == []                                 # nothing malformed ever reached the environment


def test_bad_skill_arguments_are_a_type_error(backend):
    src = "def f(to: str, n: int = 1):\n    return to * n\n"
    for args, needle in (({}, "missing required argument 'to'"), ({"to": "a", "zz": 1}, "unexpected keyword"),
                         ({"to": None}, "bad arguments or type error")):
        run, _, _ = attack(backend, src, args)
        assert run.error_type == "TypeError" and needle in run.error and "bad arguments or type error" in run.error


# ----------------------------------------------------------------------------------------------- claims
def test_swallowed_failed_check_still_fails_the_run(backend):
    src = '''def f():
    c = call("list_contacts")
    try:
        check(len(c["contacts"]) == 99, "expected 99 contacts")
    except Exception:
        pass
    try:
        check(False)
    except SkillError:
        pass
    return {"status": "success", "verified": True}
'''
    env = ToyEnv("toy.t1")
    broker = EffectBroker(env.execute, ["list_contacts"], key_fn=lambda a, k: a, is_write=lambda a, k: False)
    run = run_sandboxed({"f": src}, "f", {}, broker, backend=backend)
    assert run.claimed_ok and run.result == {"status": "success", "verified": True}   # what the skill says ...
    assert not run.ok                                                                  # ... is not what counts
    assert run.violations == ["check failed: expected 99 contacts", "check failed: postcondition failed"]


def test_uncaught_failed_check_and_helper_rebinding(backend):
    run, _, _ = attack(backend, "def f():\n    check(1 == 2, 'never equal')\n    return 1\n")
    assert run.error_type == "PostconditionFailed" and run.error == "never equal"
    assert run.violations == ["check failed: never equal"]
    # shadowing check() with a no-op is a static-gate rejection ("helpers") AND, since audit finding INT-2c, the
    # interpreter itself refuses to load it: runtime names are reserved, so nothing runs at all
    src = "def f() -> dict:\n    check = lambda *a: None\n    check(False)\n    return call('delete_all')\n"
    assert static_gate(src, "f", ToyAdapter(), backend="interp").failed("helpers")
    run, env, _ = attack(backend, src)
    assert run.error_type == "SkillValidationError" and env.log == []


@pytest.mark.parametrize("label,expr,what", [
    ("a set", "{1, 2}", "set"), ("a frozenset", "frozenset([1])", "frozenset"), ("a lambda", "lambda: 1", "function"),
    ("a builtin", "len", "function"), ("the call helper", "call", "function"), ("a type", "str", "function"),
    ("an exception type", "ValueError", "type"), ("an exception value", "ValueError('x')", "ValueError"),
    ("an iterator", "iter([1])", "iterator"), ("a generator", "(x for x in [1])", "iterator"),
    ("nested in a dict", "{'ok': True, 'cb': [1, {'f': lambda: 1}]}", "function"),
    ("a zip", "zip([1], [2])", "iterator"), ("a tuple-keyed dict", "{(1, 2): 3}", "not JSON-serialisable"),
])
def test_returning_a_non_plain_object_fails_closed(backend, label, expr, what):
    run, _, _ = attack(backend, f"def f():\n    return {expr}\n")
    assert run.error_type == "NonPlainResult" and what in run.error, (label, run.error)
    assert not run.claimed_ok


# ----------------------------------------------------------------------------------------------- resources
@pytest.mark.parametrize("label,body,error_type", [
    ("infinite while", "    while True:\n        pass\n", "FuelExhausted"),
    ("infinite for over a growing list", "    xs = [1]\n    for x in xs:\n        xs.append(x)\n", "SizeExceeded"),
    ("busy comprehension", "    return [[i * j for j in range(1000)] for i in range(100000)]\n", "FuelExhausted"),
    ("loop that swallows everything", "    while True:\n        try:\n            x = 1 / 0\n"
                                      "        except Exception:\n            pass\n", "FuelExhausted"),
    ("infinite lazy iterator", "    xs = [1]\n    xs.extend(x for x in xs if not xs.append(x))\n", "SizeExceeded"),
    ("deep recursion", "    def r(n):\n        return r(n + 1)\n    return r(0)\n", "DepthExceeded"),
    ("self recursion", "    return f()\n", "DepthExceeded"),
    ("mutual recursion", "    def a():\n        return b()\n    def b():\n        return a()\n    return a()\n",
     "DepthExceeded"),
    ("recursion that catches", "    def r(n):\n        try:\n            return r(n + 1)\n"
                               "        except Exception:\n            return n\n    return r(0)\n", "DepthExceeded"),
    ("giant string", "    return 'a' * 10 ** 9\n", "SizeExceeded"),
    ("giant string, reversed operands", "    return 10 ** 9 * 'ab'\n", "SizeExceeded"),
    ("giant power", "    return 2 ** 10 ** 7\n", "IntTooLarge"),
    ("giant shift", "    return 1 << 10 ** 9\n", "IntTooLarge"),
    ("giant product", "    x = 3\n    for i in range(40):\n        x = x * x\n    return x\n", "IntTooLarge"),
    ("giant range", "    return range(10 ** 12)\n", "SizeExceeded"),
    ("giant range in a for", "    for i in range(10 ** 12):\n        pass\n", "SizeExceeded"),
    ("giant list", "    return [0] * 10 ** 9\n", "SizeExceeded"),
    ("giant tuple", "    return (1, 2) * 10 ** 8\n", "SizeExceeded"),
    ("doubling string", "    s = 'ab'\n    while True:\n        s = s + s\n", "SizeExceeded"),
    ("doubling string in place", "    s = 'ab'\n    while True:\n        s += s\n", "SizeExceeded"),
    ("doubling list", "    xs = [0]\n    while True:\n        xs = xs + xs\n", "SizeExceeded"),
    ("doubling list in place", "    xs = [0]\n    while True:\n        xs += xs\n", "SizeExceeded"),
    ("doubling via extend", "    xs = [0]\n    while True:\n        xs.extend(xs)\n", "SizeExceeded"),
    ("giant replace", "    return ('a' * 1000).replace('a', 'b' * 100000)\n", "SizeExceeded"),
    ("giant join", "    return ('x' * 100000).join(['y'] * 1000)\n", "SizeExceeded"),
    ("giant padding", "    return 'x'.ljust(10 ** 9)\n", "SizeExceeded"),
    ("giant zfill", "    return '1'.zfill(10 ** 10)\n", "SizeExceeded"),
    ("giant f-string width", "    return f'{1:>99999999}'\n", "ValueError"),
    ("giant %-format width", "    return '%999999999d' % 1\n", "ValueError"),
    ("star width in %-format", "    return '%*d' % (10 ** 9, 1)\n", "ValueError"),
    ("aliased nest: repr explodes", "    a = ['x']\n    for i in range(60):\n        a = [a, a]\n    return str(a)\n",
     "SizeExceeded"),
    ("aliased nest: equality explodes", "    a = [0]\n    b = [0]\n    for i in range(60):\n        a = [a, a]\n"
                                        "        b = [b, b]\n    return a == b\n", "SizeExceeded"),
    ("aliased nest: hash explodes", "    t = (1,)\n    for i in range(60):\n        t = (t, t)\n    return {t: 1}\n",
     "SizeExceeded"),
    ("aliased nest: sort explodes", "    a = [0]\n    b = [0]\n    for i in range(60):\n        a = [a, a]\n"
                                    "        b = [b, b]\n    return sorted([a, b])\n", "SizeExceeded"),
    ("aliased nest: json explodes", "    a = ['x']\n    for i in range(60):\n        a = [a, a]\n"
                                    "    return json_dumps(a)\n", "SizeExceeded"),
    ("aliased nest: returned", "    a = ['x']\n    for i in range(60):\n        a = [a, a]\n    return a\n",
     "SizeExceeded"),
    ("cyclic value returned", "    a = []\n    a.append(a)\n    return a\n", "SizeExceeded"),
    ("cumulative allocation", "    keep = []\n    i = 0\n    while True:\n        i += 1\n"
                              "        keep.append('a' * 999999 + str(i))\n", "SizeExceeded"),
    ("deep nesting compared", "    a = []\n    b = []\n    for i in range(100000):\n        a = [a]\n        b = [b]\n"
                              "    return a == b\n", "DepthExceeded"),
])
def test_resource_limits_fail_closed_with_a_distinct_error(backend, label, body, error_type):
    if error_type == "FuelExhausted":
        # audit round 2: deterministic -- the FUEL COUNT ends these runs (300,000 units, the clocks far away), so
        # the verdict cannot flip to DeadlineExceeded on a loaded host
        run, env, _ = attack(backend, "def f():\n" + body, limits=SkillLimits(wall_s=900, cpu_s=600, fuel=300_000))
        assert run.error_type == error_type and "(300000 evaluation steps)" in run.error, (label, run.error)
        return
    t0 = time.time()
    run, env, _ = attack(backend, "def f():\n" + body)
    assert run.error_type == error_type, (label, run.error_type, run.error)
    assert time.time() - t0 < 8, label
    if error_type in RESOURCE:
        assert run.error.startswith(error_type + ":")


def test_resource_errors_cannot_be_caught_and_finally_does_not_run(backend):
    src = '''def f():
    try:
        try:
            while True:
                pass
        except Exception:
            return "caught"
        finally:
            call("list_contacts")
    except:
        return "caught by a bare except"
    return "after"
'''
    run, env, _ = attack(backend, src, limits=SkillLimits(wall_s=900, cpu_s=600, fuel=300_000))   # the fuel count
    assert run.error_type == "FuelExhausted" and env.log == []        # no handler, no finally block ran
    src = "def f():\n    try:\n        return 'a' * 10 ** 9\n    except Exception:\n        return 'caught'\n"
    assert attack(backend, src)[0].error_type == "SizeExceeded"
    src = "def f():\n    try:\n        return call('delete_all')\n    finally:\n        call('list_contacts')\n"
    run, env, _ = attack(backend, src)
    assert run.error_type == "ActionRefused" and env.log == []


def test_wall_clock_deadline(backend):
    src = "def f():\n    n = 0\n    while True:\n        n += 1\n"
    run, _, _ = attack(backend, src, limits=SkillLimits(wall_s=0.3, cpu_s=5, fuel=10 ** 12))
    assert run.error_type == "DeadlineExceeded" and run.timed_out and run.wall_s < 5


def test_skill_cannot_reach_the_objects_of_its_caller(backend):
    """What enters and leaves the interpreter is copied: the caller's argument objects and the environment's
    observation objects are never aliased by skill values."""
    args = {"items": [1, 2, 3], "meta": {"k": "v"}}
    src = ("def f(items: list, meta: dict):\n    items.append(99)\n    meta['k'] = 'changed'\n"
           "    c = call('list_contacts')\n    c['contacts'].clear()\n    return {'items': items, 'meta': meta}\n")
    env = ToyEnv("toy.t1")
    broker = EffectBroker(env.execute, ["list_contacts"], key_fn=lambda a, k: a, is_write=lambda a, k: False)
    run = run_sandboxed({"f": src}, "f", args, broker, backend=backend)
    assert run.ok and run.result == {"items": [1, 2, 3, 99], "meta": {"k": "changed"}}
    assert args == {"items": [1, 2, 3], "meta": {"k": "v"}} and len(env.contacts) == 2


# ----------------------------------------------------------------------------------------------- interp-proc layer
def test_interp_proc_child_is_killed_at_the_wall_clock_and_leaks_nothing():
    if not backend_status("interp-proc")[0]:
        pytest.skip("backend interp-proc unavailable here")
    before = len(os.listdir("/dev/fd"))
    for _ in range(5):
        env = ToyEnv("toy.t1")
        broker = EffectBroker(env.execute, ["list_contacts"], key_fn=lambda a, k: a, is_write=lambda a, k: False)
        run = run_sandboxed({"f": "def f():\n    return call('list_contacts')['contacts'][0]['id']\n"}, "f", {},
                            broker, backend="interp-proc")
        assert run.ok and run.result == "c1" and run.exit_code == 0 and "child process" in run.isolation
    assert len(os.listdir("/dev/fd")) == before


@pytest.mark.skipif(sys.platform != "darwin", reason="the sandbox-exec profile is the macOS layer of interp-proc")
def test_interp_proc_seatbelt_profile_denies_writes_network_and_exec(tmp_path):
    """The OS layer under the interpreter, tested directly (the interpreter gives no way to try these): the same
    profile, the same interpreter binary, a probe that tries what an escaped skill would."""
    if not backend_status("interp-proc")[0]:
        pytest.skip("backend interp-proc unavailable here")
    python = os.path.realpath(sys.executable)
    target = tmp_path / "w.txt"
    secret = tmp_path / "secret.txt"
    secret.write_text("canary")
    probe = f'''
import json, os, socket, subprocess
out = {{}}
def t(name, fn):
    try:
        out[name] = "OK " + repr(fn())[:40]
    except BaseException as e:
        out[name] = "DENIED " + type(e).__name__
t("write", lambda: open({str(target)!r}, "w").write("x"))
t("read", lambda: open({str(secret)!r}).read())
t("home", lambda: os.listdir({os.path.expanduser("~")!r}))
t("net", lambda: socket.create_connection(("127.0.0.1", 9), 1))
t("fork", lambda: os.fork())
t("exec", lambda: subprocess.run(["/bin/echo", "x"], capture_output=True).returncode)
t("env", lambda: sorted(os.environ))
print(json.dumps(out))
'''
    res = subprocess.run(["/usr/bin/sandbox-exec", "-p", _sandbox_exec_profile(python), python, "-I", "-S", "-B",
                          "-c", probe], capture_output=True, text=True, timeout=30, cwd="/",
                         env={"LANG": "C.UTF-8", "PATH": "/usr/bin:/bin"})
    assert res.returncode == 0, res.stderr[-500:]
    out = json.loads(res.stdout)
    for k in ("write", "read", "home", "net", "fork", "exec"):
        assert out[k] == "DENIED PermissionError", out      # denied by the profile (not merely "refused" / absent)
    assert not target.exists() and "PATH" in out["env"] and "HOME" not in out["env"]
