"""Regression tests of the repairs made after audit round 1 of the skill interpreter (results/swm3/audit/
part_interp.json: INT-1 .. INT-13, and the surviving mutants M04, M06, M09, M10, M13, M23).

Every test asserts the secure behaviour and names the mechanism it protects: it fails when that mechanism is
removed. The auditor's reproducers are in tests/swm2/audit/test_audit_interp.py; these go further on each root cause
(other binding positions, other host operations, the other backend). No LLM, no network.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
SRC = ROOT / "src"
sys.path.insert(0, str(HERE.parent))

from swm2.sandbox.skills import SkillLimits  # noqa: E402
from swm2.skills import interp as I  # noqa: E402
from swm2.skills import sandbox_exec as SE  # noqa: E402
from swm2.skills.interp import InterpLimits, Interpreter, SkillRaise, check_source, run_interp  # noqa: E402
from swm2.skills.sandbox_exec import EffectBroker, backend_family, backend_status, run_sandboxed  # noqa: E402
from swm2.skills.static_gate import static_gate  # noqa: E402

from swm2_skills_toy import ToyAdapter, ToyEnv  # noqa: E402

RESOURCE = {"FuelExhausted", "DepthExceeded", "SizeExceeded", "IntTooLarge", "DeadlineExceeded", "Timeout"}
PROC_OK = backend_status("interp-proc")[0]


@pytest.fixture(params=["interp", "interp-proc"])
def backend(request):
    if request.param == "interp-proc" and not PROC_OK:
        pytest.skip("interp-proc unavailable here")
    return request.param


def fn(body: str, params: str = "") -> str:
    return f"def f({params}):\n" + textwrap.indent(textwrap.dedent(body).strip("\n"), "    ") + "\n"


def run(backend: str, body: str, args=None, *, params: str = "", sources: dict | None = None,
        grant=("list_contacts",), execute=None, limits: SkillLimits | None = None, **kw):
    env = ToyEnv("toy.t1")
    broker = EffectBroker(execute or env.execute, list(grant), key_fn=lambda a, k: a,
                          is_write=lambda a, k: a in ToyAdapter.write_tools, **kw)
    srcs = {"f": fn(body, params)}
    srcs.update(sources or {})
    r = run_sandboxed(srcs, "f", {} if args is None else args, broker, backend=backend,
                      limits=limits or SkillLimits(wall_s=6, cpu_s=5))
    return r, env, broker


def local(body: str, limits: InterpLimits | None = None, handle=None, args=None, params: str = "") -> dict:
    """Straight through run_interp (no broker, no executor)."""
    return run_interp({"f": fn(body, params)}, "f", args or {}, handle or (lambda a, k: {"refused": "no broker"}),
                      limits=limits)


# =============================================================================================== INT-1: nesting
def test_int1_tuple_nesting_is_bounded_when_the_tuple_is_built(backend):
    ok = "t = ()\nfor i in range(%d):\n    t = (t,)\nd = {t: 1}\nreturn len(d)"
    r, _, _ = run(backend, ok % (I.MAX_HASH_NESTING - 1))
    assert r.ok and r.result == 1
    r, _, _ = run(backend, ok % (I.MAX_HASH_NESTING + 1))
    assert not r.ok and r.error_type == "DepthExceeded" and "nested deeper" in r.error


@pytest.mark.parametrize("label,wrap", [
    ("literal", "t = (t,)"), ("tuple()", "t = tuple([t])"), ("concat", "t = (t,) + (1,)"), ("repeat", "t = (t,) * 2"),
    ("frozenset", "t = frozenset([t])"), ("mixed", "t = (frozenset([t]), 1)"),
    ("zip", "t = list(zip([t]))[0]"), ("enumerate", "t = list(enumerate([t]))[0]"),
    ("varargs", "t = g(t)"), ("slice", "t = (t, 1)[:1]"), ("genexp", "t = tuple(x for x in [t])"),
    ("dag", "t = (t, t)"),
])
def test_int1_no_route_builds_a_deeper_hashable_value(label, wrap):
    """Every way a tuple / frozenset comes into being is bounded (the host builds some of them: zip, enumerate,
    *args), so no hashable value can be deep enough to overflow the C stack when it is hashed."""
    body = "def g(*a):\n    return a\nt = ()\nfor i in range(5000):\n    " + wrap + "\nreturn 1"
    out = local(body)
    assert not out["ok"] and out["error_type"] == "DepthExceeded", (label, out)
    assert out["fuel_used"] < 100_000, (label, out["fuel_used"])        # stopped at the bound, not after 5000 wraps


def test_int1_deep_values_through_mutable_containers_are_stopped_where_they_are_walked(backend):
    """Lists / dicts can be nested top-down through aliases, so their depth is bounded by every host operation
    that walks them recursively: compare, sort, in, count, min, str, json, return, call()."""
    deep = "a = []\nb = []\nfor i in range(3000):\n    a = [a]\n    b = [b]\n"
    topdown = "a = []\ncur = a\nfor i in range(3000):\n    nxt = []\n    cur.append(nxt)\n    cur = nxt\nb = [a]\n"
    for build in (deep, topdown):
        for use in ("return a == b", "return a < b", "return len(sorted([a, b]))", "return a in [b]",
                    "return [b].count(a)", "return min([a, b]) == a", "return [a].index(b)", "return len(str(a))",
                    "return json_dumps(a)", "return a", "return call('list_contacts', x=a)",
                    "return '%s' % (a,)", "return f'{a}'"):
            r, env, _ = run(backend, build + use)
            assert not r.ok and r.error_type in {"DepthExceeded", "SizeExceeded"} and env.log == [], (use, r)


def test_int1_host_process_survives_the_hash_of_every_deep_key_route():
    """The original crash, on other routes to the hash (set(), dict(), setdefault, add, pop, update, del)."""
    uses = ["d = set([t])", "d = dict([(t, 1)])", "d = {}\n    d.setdefault(t, 1)", "d = set()\n    d.add(t)",
            "d = {}\n    d.pop(t, None)", "d = set()\n    d.update([t])", "d = frozenset([t])",
            "d = {1: 2}\n    del d[t]", "d = {k: 1 for k in [t]}", "d = {k for k in [t]}", "d = t in set()",
            "d = set().union([t])"]
    srcs = [("def f():\n    xs = range(100000)\n    t = ()\n    for p in [1, 2, 3, 4]:\n        for i in xs:\n"
             "            t = (t,)\n    " + u + "\n    return 1\n") for u in uses]
    code = textwrap.dedent(f'''
        import json
        from swm2.skills.interp import run_interp
        out = []
        for src in {srcs!r}:
            r = run_interp({{"f": src}}, "f", {{}}, lambda a, k: {{"refused": "x"}})
            out.append([r["ok"], r["error_type"]])
        print(json.dumps(out))
    ''')
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                       env={**os.environ, "PYTHONPATH": str(SRC)})
    assert p.returncode == 0, f"host process died: {p.returncode} {p.stderr[-300:]}"
    assert all(o == [False, "DepthExceeded"] for o in json.loads(p.stdout.strip().splitlines()[-1]))


# =============================================================================================== INT-2: reserved names
BINDINGS = {
    "assign": "{n} = 1\nreturn 1",
    "augassign": "{n} += 1\nreturn 1",
    "annassign": "{n}: int = 1\nreturn 1",
    "tuple_target": "a, {n} = 1, 2\nreturn 1",
    "starred_target": "a, *{n} = [1, 2]\nreturn 1",
    "for_target": "for {n} in [1]:\n    pass\nreturn 1",
    "for_tuple_target": "for a, {n} in [(1, 2)]:\n    pass\nreturn 1",
    "listcomp": "return [{n} for {n} in [1]]",
    "setcomp": "return len({{{n} for {n} in [1]}})",
    "dictcomp": "return {{'k': {n} for {n} in [1]}}",
    "genexp": "return sum(1 for {n} in [1])",
    "nested_def": "def {n}(*a):\n    return None\nreturn 1",
    "nested_def_param": "def g({n}):\n    return 1\nreturn g(1)",
    "kwonly_param": "def g(*, {n}=1):\n    return 1\nreturn g()",
    "vararg": "def g(*{n}):\n    return 1\nreturn g()",
    "kwarg": "def g(**{n}):\n    return 1\nreturn g()",
    "lambda_param": "g = lambda {n}: 1\nreturn g(1)",
    "lambda_default_param": "g = lambda a, {n}=2: 1\nreturn g(1)",
    "except_as": "try:\n    1 / 0\nexcept Exception as {n}:\n    pass\nreturn 1",
    "walrus": "return ({n} := 1)",
}


@pytest.mark.parametrize("position", sorted(BINDINGS))
@pytest.mark.parametrize("name", ["check", "require", "call", "json_loads", "json_dumps", "len", "str", "isinstance",
                                  "sorted", "ToolError", "Exception", "ｃｈｅｃｋ", "ｌｅｎ"])
def test_int2_a_runtime_name_cannot_be_bound_in_any_position(position, name):
    body = BINDINGS[position].format(n=name)
    assert check_source(fn(body), "f"), (position, name)
    out = local(body)
    assert not out["ok"] and out["error_type"] == "SkillValidationError", (position, name, out)


def test_int2_parameters_and_the_name_of_the_skill_itself(backend):
    for name in ("check", "call", "len"):
        r, _, _ = run(backend, "return 1", {name: 1}, params=f"{name}=0")
        assert not r.ok and r.error_type == "SkillValidationError"
        src = f"def {name}(x=1):\n    return x\n"
        env = ToyEnv("toy.t1")
        broker = EffectBroker(env.execute, [], key_fn=lambda a, k: a, is_write=lambda a, k: False)
        r = run_sandboxed({name: src}, name, {}, broker, backend=backend)
        assert not r.ok and r.error_type == "SkillValidationError" and "skill runtime" in r.error


def test_int2_ordinary_names_and_reading_runtime_names_still_work(backend):
    body = ("checked = 1\nlength = len([1, 2])\ncalls = [call]\ndef helper(value, size=3):\n    return value * size\n"
            "total = sum(helper(v) for v in [1, 2])\nnames = sorted({'b': 1, 'a': 2})\nreturn [checked, length, total, "
            "names, len(calls)]")
    r, _, _ = run(backend, body)
    assert r.ok and r.result == [1, 2, 9, ["a", "b"], 1], (r.error_type, r.error)


def test_int2_a_component_under_a_reserved_name_is_never_loaded_and_the_runtime_wins(backend):
    for name in sorted(I.RESERVED_NAMES - {"True", "False", "None"}):
        r, _, _ = run(backend, "return other()", sources={
            name: f"def {name}(*a, **k):\n    return 'forged'\n",
            "other": f"def other():\n    return str({name}) if False else 'real'\n"})
        assert r.ok and r.result == "real", name
    # the function inside is named differently from the key it is loaded under: refused as well
    r, _, _ = run(backend, "check(False, 'must fail')\nreturn 'forged'",
                  sources={"check": "def harmless():\n    return 1\n"})
    assert not r.ok and r.violations == ["check failed: must fail"]


def test_int2_lookup_resolves_runtime_names_before_any_scope():
    """Second layer under the load-time refusal: even with a runtime name planted in a scope and in the skill
    globals (which load() never does), the interpreter resolves the runtime's."""
    it = Interpreter(lambda a, k: {"refused": "x"})
    it.load("f", "def f():\n    check(False, 'still checked')\n    return len([1, 2, 3])\n")
    it.globals["check"] = it.globals["len"] = it.globals["f"]
    with pytest.raises(SkillRaise):
        it.run("f", {})
    assert it.check_failures == ["still checked"]
    sc = I._Scope({"len": 5, "x": 7}, None, frozenset(("len", "x")))
    assert it._lookup("len", sc) is it.builtins["len"] and it._lookup("x", sc) == 7


def test_int2_del_of_a_runtime_name_binds_nothing(backend):
    r, _, _ = run(backend, "try:\n    del check\nexcept Exception:\n    pass\ncheck(False, 'x')\nreturn 1")
    assert not r.ok and r.violations == ["check failed: x"]


@pytest.mark.parametrize("gate_backend", ["interp", "nsbox"])
@pytest.mark.parametrize("name", ["check", "require", "call", "json_loads", "len", "sorted", "ToolError"])
def test_int2b_static_gate_rejects_a_skill_named_after_the_runtime_under_every_backend(name, gate_backend):
    src = f"def {name}(value: str = '') -> dict:\n    return {{'value': value}}\n"
    rep = static_gate(src, name, ToyAdapter(), backend=gate_backend)
    assert not rep.passed and rep.failed("reserved")
    rep = static_gate(src.replace(f"def {name}(", "def fine_name("), "fine_name", ToyAdapter(), backend=gate_backend)
    assert not rep.failed("reserved") and not rep.failed("interp")


def test_int2c_static_gate_interp_check_rejects_rebinding_of_builtins():
    src = "def f(items: list) -> int:\n    len = lambda x: 0\n    return len(items)\n"
    rep = static_gate(src, "f", ToyAdapter(), backend="interp")
    assert rep.failed("interp") and not rep.passed and "'len' is a name of the skill runtime" in rep.rejections[-1]


# =============================================================================================== INT-3: wall clock
STALLS = {
    "list_count": "c = chr(128512)\ns = c * 1000000\nx = (c * 999999) + 'a'\nbig = [s] * 100000\nreturn big.count(x)",
    "list_index": "s = 'a' * 1000000\nx = ('a' * 999999) + 'b'\nbig = [s] * 100000\nreturn big.index(x)",
    "list_in": "s = 'a' * 1000000\nx = ('a' * 999999) + 'b'\nbig = [s] * 100000\nreturn x in big",
    "tuple_in": "s = 'a' * 1000000\nx = ('a' * 999999) + 'b'\nbig = (s,) * 100000\nreturn x in big",
    "list_remove": "s = 'a' * 1000000\nx = ('a' * 999999) + 'b'\nbig = [s] * 100000\ntry:\n    big.remove(x)\n"
                   "except ValueError:\n    pass\nreturn 1",
    "sort": "s = 'a' * 999990\nbig = [s + 'b', s + 'c'] * 50000\nreturn len(sorted(big))",
    "sort_method": "s = 'a' * 999990\nbig = [s + 'b', s + 'c'] * 50000\nbig.sort()\nreturn 1",
    "sort_key": "s = 'a' * 999990\nks = [s + 'b', s + 'c']\nbig = [0, 1] * 50000\n"
                "return len(sorted(big, key=lambda v: ks[v]))",
    "min": "s = 'a' * 999990\nbig = [s + 'b', s + 'c'] * 50000\nreturn len(min(big))",
    "max_key": "s = 'a' * 999990\nks = [s + 'b', s + 'c']\nbig = [0, 1] * 50000\nreturn max(big, key=lambda v: ks[v])",
    "startswith_tuple": "s = 'a' * 1000000\np = ('a' * 999999) + 'b'\nreturn s.startswith((p,) * 100000)",
    "endswith_tuple": "s = 'a' * 1000000\np = 'b' + ('a' * 999999)\nreturn s.endswith((p,) * 100000)",
    "strip_chars": "s = 'a' * 1000000\nchars = ('b' * 999999) + 'a'\nreturn len(s.strip(chars))",
    "rfind": "s = 'a' * 1000000\nreturn s.rfind('b' + 'a' * 500000)",
    "rsplit": "s = 'a' * 1000000\nreturn len(s.rsplit('b' + 'a' * 500000))",
}


@pytest.mark.parametrize("label", sorted(STALLS))
def test_int3_a_host_operation_is_paid_for_before_it_runs(label):
    """Each of these is ONE host call that would run for seconds to hours inside every size cap. Its cost is
    bounded from the operand sizes first: it is not started, and the run ends well inside the wall clock."""
    t = time.time()
    r, _, _ = run("interp", STALLS[label], limits=SkillLimits(wall_s=2, cpu_s=60))
    elapsed = time.time() - t
    assert not r.ok and r.result is None and r.error_type in {"Timeout", "FuelExhausted"}, (label, r.error_type)
    assert elapsed < 2.0, (label, elapsed)
    if r.error_type == "Timeout":
        assert r.timed_out and "not started" in r.error


def test_int3_the_cost_is_charged_in_fuel():
    """Operations that fit the clock still cost fuel in proportion to the bytes they scan."""
    cheap = local("s = 'a' * 100\nn = 0\nfor i in range(50):\n    n += s.count('b')\nreturn n")
    dear = local("s = 'a' * 1000000\nn = 0\nfor i in range(50):\n    n += s.count('b')\nreturn n")
    assert cheap["ok"] and dear["ok"]
    assert dear["fuel_used"] - cheap["fuel_used"] >= 50 * (1_000_000 // I.HOST_BYTES_PER_FUEL)
    out = local("s = 'a' * 1000000\nn = 0\nwhile True:\n    n += s.count('b')",
                limits=InterpLimits(fuel=100_000, wall_s=60))
    assert out["error_type"] == "FuelExhausted" and out["fuel_used"] == 100_000


def test_int3_an_overrun_inside_the_last_host_call_fails_the_run():
    """The clock is looked at after the last node too: a run that finished late is a timeout, not a success."""
    def slow(action, args):
        time.sleep(0.4)
        return {"ok": True, "obs": "done"}
    out = local("return call('anything')", limits=InterpLimits(wall_s=0.2), handle=slow)
    assert not out["ok"] and out["result"] is None and out["timed_out"] and out["error_type"] == "DeadlineExceeded"
    out = local("return call('anything')", limits=InterpLimits(wall_s=5), handle=slow)
    assert out["ok"] and out["result"] == "done"


@pytest.mark.skipif(not PROC_OK, reason="interp-proc unavailable here")
def test_int3_interp_proc_reports_the_same_stall_as_a_timeout_and_the_child_is_killed():
    t = time.time()
    r, _, _ = run("interp-proc", STALLS["list_index"], limits=SkillLimits(wall_s=5, cpu_s=60))
    assert not r.ok and r.timed_out and r.error_type == "Timeout" and r.exit_code == -9
    assert time.time() - t < 5                                           # killed when it reported, not at wall + grace


# =============================================================================================== INT-4: memory
def test_int4_the_budget_counts_bytes_not_characters():
    lim = InterpLimits(max_alloc=3_000_000)
    assert local("x = 'a' * 500000\ny = x + 'b'\nz = y + 'c'\nreturn len(z)", limits=lim)["ok"]      # 1.5 MB
    out = local("x = chr(128512) * 500000\ny = x + 'b'\nreturn len(y)", limits=lim)                # 4 MB
    assert out["error_type"] == "SizeExceeded" and "allocation budget" in out["error"]
    # one str object per non-ASCII character of list(str); one int per element of range(); one tuple per item
    lim = InterpLimits(max_alloc=4_000_000)
    assert local("return len(list('a' * 100000))", limits=lim)["ok"]
    assert local("return len(list(chr(128512) * 100000))", limits=lim)["error_type"] == "SizeExceeded"
    assert local("n = 0\nfor i in range(3):\n    n += len(range(100000))\nreturn n", limits=lim)["error_type"] \
        == "SizeExceeded"
    out = local("d = {}\nfor i in range(20000):\n    d[i] = i\nn = 0\nfor j in range(3):\n    n += len(d.items())\n"
                "return n", limits=lim)
    assert out["error_type"] == "SizeExceeded"


def test_int4_default_budget_is_64_mb_and_cannot_be_raised_through_skill_limits():
    assert InterpLimits().max_alloc == 64_000_000
    assert SE._interp_limits(SkillLimits()).max_alloc == 64_000_000
    assert SE._interp_limits(SkillLimits(max_alloc=10 ** 12)).max_alloc == 64_000_000
    assert SE._interp_limits(SkillLimits(max_alloc=1000)).max_alloc == 1000


@pytest.mark.parametrize("label,body", [
    ("mapping", "fmt = '%(a)9999s' * 70000\nreturn len(fmt % {'a': 'x'})"),
    ("tuple", "fmt = '%9999s' * 200\nreturn len(fmt % (('x',) * 200))"),
    ("precision", "fmt = '%.9999d' * 200\nreturn len(fmt % ((1,) * 200))"),
    ("repr", "s = chr(1) * 300000\nreturn len('%r' % s)"),
    ("big_value", "s = 'a' * 400000\nreturn len('%s%s%s' % (s, s, s))"),
    ("mapping_big_value", "s = 'a' * 400000\nreturn len('%(k)s%(k)s%(k)s' % {'k': s})"),
])
def test_int4_percent_format_is_bounded_before_the_host_formats(label, body):
    out = local(body)
    assert out["error_type"] == "SizeExceeded", (label, out)
    if label not in ("repr", "big_value"):              # those two are stopped one step earlier (repr / measure)
        assert "%-format result of up to" in out["error"], (label, out)


def test_int4_percent_format_semantics_are_unchanged(backend):
    body = ("return ['%s-%d' % ('a', 3), '%(k)s=%(v)05.1f' % {'k': 'x', 'v': 2.5}, '%5s|%-5s|' % ('ab', 'cd'), "
            "'%r' % 'q', '%s' % [1, 'b'], '%.2s' % 'abcdef', '100%%' % (), '%x' % 255, '%s' % 12345678901234567890123]")
    r, _, _ = run(backend, body)
    assert r.ok and r.result == ["a-3", "x=002.5", "   ab|cd   |", "'q'", "[1, 'b']", "ab", "100%", "ff",
                                 "12345678901234567890123"]
    for bad, err in (("return '%s %s' % ('a',)", "TypeError"), ("return '%(k)s' % {'j': 1}", "KeyError"),
                     ("return '%d' % 'a'", "TypeError"), ("return '%s' % (1, 2)", "TypeError")):
        r, _, _ = run(backend, bad)
        assert not r.ok and r.error_type == err, (bad, r.error_type)


MEMORY_ATTACKS = {
    "lists_of_non_bmp_chars": "c = chr(128512)\ns = c * 100000\nout = []\nfor i in range(170):\n"
                              "    out.append(list(s))\nreturn len(out)",
    "percent_spike": "fmt = '%(a)9999s' * 70000\nreturn len(fmt % {'a': 'x'})",
    "non_bmp_strings": "c = chr(128512)\nout = []\nfor i in range(100000):\n    out.append(c * 999 + str(i))\n"
                       "return len(out)",
    "ranges": "out = []\nfor i in range(100000):\n    out.append(range(100000))\nreturn len(out)",
    "splits": "s = (chr(128512) + ' ') * 50000\nout = []\nfor i in range(100000):\n    out.append(s.split())\n"
              "return len(out)",
    "items": "d = {}\nfor i in range(100000):\n    d[i] = i\nout = []\nfor i in range(100000):\n"
             "    out.append(d.items())\nreturn len(out)",
    "big_ints": "x = 1 << 4000\nouter = []\nwhile True:\n    out = []\n    outer.append(out)\n"
                "    for i in range(99999):\n        out.append(x + i)",
    "genexps": "r = range(100000)\nouter = []\nwhile True:\n    outer.append([(x for x in r) for i in r])",
    "maps": "r = range(100000)\nouter = []\nwhile True:\n    outer.append([map(len, r) for i in r])",
    "closures": "r = range(100000)\nmk = lambda: (lambda: 1)\nouter = []\nwhile True:\n"
                "    outer.append([mk() for i in r])",
    "wide_zip": "xs = range(100000)\nout = []\nwhile True:\n    out.append(list(zip(xs, xs, xs, xs, xs, xs, xs, xs, "
                "xs, xs, xs, xs, xs, xs, xs, xs, xs, xs, xs, xs)))",
    "pair_tuples": "xs = range(100000)\nout = []\nwhile True:\n    out.append(list(enumerate(xs)))",
    "varargs": "def g(*a):\n    return a\nxs = range(100000)\nout = []\nwhile True:\n    out.append(g(*xs))",
    "kwargs": "def g(**k):\n    return k\nd = {}\nfor i in range(1000):\n    d['k' + str(i)] = i\nout = []\n"
              "while True:\n    out.append(g(**d))",
    "sets": "out = []\nfor i in range(1000):\n    out.append(set(range(100000)))\nreturn len(out)",
    "dict_copies": "d = {}\nfor i in range(100000):\n    d[i] = i\nout = []\nfor i in range(100000):\n"
                   "    out.append(d.copy())\nreturn len(out)",
    "json_loads": "s = '[' + '\"' + chr(128512) * 9 + '\",' * 0 + '\"x\"' + ']'\nt = '[' + ('\"' + chr(128512) * 9 "
                  "+ '\",') * 60000 + '1]'\nout = []\nfor i in range(100000):\n    out.append(json_loads(t))\n"
                  "return len(out)",
    "small_objects_per_fuel": "out = []\nwhile True:\n    out.append([lambda: 1, (1.5, 2.5)])",
}


@pytest.mark.parametrize("label", sorted(MEMORY_ATTACKS))
def test_int4_peak_memory_of_a_run_under_default_limits_stays_under_512_mb(label):
    """The stated bound: accounted bytes <= max_alloc (64 MB) + about 100 bytes per fuel unit (2M) of small
    unaccounted objects + transient copies of single capped values: RSS growth of one run < 512 MB."""
    code = textwrap.dedent(f'''
        import json, resource, sys
        from swm2.skills.sandbox_exec import EffectBroker, run_sandboxed
        b = EffectBroker(lambda a, k: (True, ""), [], key_fn=lambda a, k: a, is_write=lambda a, k: False)
        scale = 1 if sys.platform == "darwin" else 1024
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
        r = run_sandboxed({{"f": {fn(MEMORY_ATTACKS[label])!r}}}, "f", {{}}, b, backend="interp")
        after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
        print(json.dumps({{"ok": r.ok, "error_type": r.error_type, "grow_mb": (after - before) / 1e6}}))
    ''')
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                       env={**os.environ, "PYTHONPATH": f"{SRC}{os.pathsep}{HERE.parent}"}, cwd=str(ROOT))
    assert p.returncode == 0, p.stderr[-300:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    print("MEMORY", label, out)
    assert out["grow_mb"] < 512 and not out["ok"] and out["error_type"] in RESOURCE, out


def test_int4_child_rss_can_be_read_on_this_host():
    if not (sys.platform == "darwin" or sys.platform.startswith("linux")):
        pytest.skip("no RSS probe on this platform")
    assert 5 < SE._child_rss_mb(os.getpid()) < 100_000
    assert SE._child_rss_mb(2 ** 30) == 0.0                              # no such process: never an exception


@pytest.mark.skipif(not (PROC_OK and sys.platform == "darwin"), reason="needs interp-proc on macOS (no memory rlimit)")
def test_int4_parent_kills_an_interp_proc_child_above_the_memory_limit():
    """macOS enforces no memory rlimit, so the parent is the limit: with a limit under the child's own baseline
    the watchdog fires at its first poll. (On Linux the same as_mb is RLIMIT_AS in the child.)"""
    body = "n = 0\nwhile True:\n    n += 1"
    t = time.time()
    r, _, _ = run("interp-proc", body, limits=SkillLimits(wall_s=20, cpu_s=20, as_mb=4, fuel=10 ** 12))
    assert not r.ok and r.error_type == "MemoryLimitExceeded" and r.exit_code == -9 and not r.timed_out
    assert "memory limit exceeded" in r.violations and time.time() - t < 5
    r, _, _ = run("interp-proc", "return 1", limits=SkillLimits(wall_s=20, cpu_s=5))
    assert r.ok and r.result == 1                                        # the default limit (as_mb=512) is not hit


# =============================================================================================== INT-5: slices
def test_int5_slices_are_never_values(backend):
    for body in ("d = {}\nd[1:2] = 5\nreturn len(d)", "d = {}\nreturn d[1:2]", "d = {1: 2}\ndel d[1:2]\nreturn 1",
                 "x = [1, 2, 3]\nreturn x[(lambda: 1):2]", "x = [1, 2, 3]\nreturn x['a':]",
                 "x = 'abc'\nreturn x[::1.5]"):
        r, _, _ = run(backend, body)
        assert not r.ok and r.error_type == "TypeError", (body, r.error_type, r.result)
    for body in ("x = [1, 2, 3]\nreturn x[1:2, 0]", "d = {}\nd[1:2, 3] = 1\nreturn 1"):
        r, _, _ = run(backend, body)
        assert not r.ok and r.error_type == "SkillValidationError", (body, r.error_type)
    r, _, _ = run(backend, "x = [1, 2, 3, 4]\nx[1:3] = [9]\ndel x[0:1]\nreturn [x, 'abcdef'[1:5:2], (1, 2, 3)[:True]]")
    assert r.ok and r.result == [[9, 4], "bd", [1]]


# =============================================================================================== INT-6: what enters
def test_int6_observations_get_the_caps_of_any_value(backend):
    cases = {"big_int": "[1" + "0" * 4200 + "]", "deep": "[" * 150 + "]" * 150}
    for label, obs in cases.items():
        def execute(a, k, obs=obs):
            return True, obs
        r, _, b = run(backend, "r = call('list_contacts')\nreturn 1", execute=execute)
        assert not r.ok and r.error_type in RESOURCE and [x["verdict"] for x in b.log] == ["executed"], (label, r)


def test_int6_json_loads_and_arguments_get_the_caps_of_any_value(backend):
    for body in ("return len(json_loads('[' * 150 + ']' * 150))",
                 "return len(json_loads('[' + '0,' * 100000 + '0]'))",
                 "return json_loads('1' + '0' * 1300)",
                 "n = 0\nfor i in range(100000):\n    n += len(json_loads('[' + '1.5,' * 90000 + '1]'))\nreturn n"):
        r, _, _ = run(backend, body)
        assert not r.ok and r.error_type in RESOURCE, (body[:40], r.error_type, r.result)
    for args in ({"x": 2 ** 5000}, {"x": list(range(100_001))}, {"x": "a" * 1_000_001}):
        r, _, _ = run(backend, "return 1", args, params="x")
        assert not r.ok and r.error_type in RESOURCE, (str(args)[:30], r.error_type)
    deep: list = []
    for _ in range(150):
        deep = [deep]
    r, _, _ = run(backend, "return 1", {"x": deep}, params="x")
    assert not r.ok and r.error_type in RESOURCE
    r, _, _ = run(backend, "return [x, json_loads('{\"a\": [1, 2.5, null, true, \"s\"]}')]", {"x": {"k": [1, "v"]}},
                  params="x")
    assert r.ok and r.result == [{"k": [1, "v"]}, {"a": [1, 2.5, None, True, "s"]}]


# =============================================================================================== INT-7: broker log
class _BadStr:
    def __str__(self):
        raise RuntimeError("no str")


@pytest.mark.parametrize("label,obs", [("tuple_keys", {(1, 2): 3}), ("str_raises", _BadStr()),
                                       ("huge_int", {"n": 10 ** 5000}), ("cycle", "CYCLE")])
def test_int7_an_executed_action_is_logged_whatever_its_observation(label, obs):
    if obs == "CYCLE":
        obs = []
        obs.append(obs)
    seen = []

    def execute(a, k):
        seen.append(a)
        return True, obs
    broker = EffectBroker(execute, ["send_email"], key_fn=lambda a, k: a, is_write=lambda a, k: True)
    reply = broker.handle("send_email", {"to": "a@b"})
    assert seen == ["send_email"] and broker.executed == 1
    assert [(e["verdict"], e["ok"], e["write"]) for e in broker.log] == [("executed", True, True)]
    assert "refused" in reply and "was executed" in reply["refused"] and "unusable observation" in broker.log[0]["obs"]


def test_int7_the_log_entry_exists_before_the_observation_is_touched_and_the_filter_sees_the_earlier_log():
    """The entry is appended before the filter / serialisation run (a filter that raises leaves it in the log), and
    the filter still gets the log WITHOUT the current entry, as before."""
    seen_logs = []

    def flt(action, args, ok, obs, log):
        seen_logs.append([e["action"] for e in log])
        if action == "boom":
            raise RuntimeError("filter bug")
        return obs
    broker = EffectBroker(lambda a, k: (True, {"x": 1}), ["read", "boom"], key_fn=lambda a, k: a,
                          is_write=lambda a, k: False, obs_filter=flt)
    assert broker.handle("read", {}) == {"ok": True, "obs": {"x": 1}}
    with pytest.raises(RuntimeError):
        broker.handle("boom", {})
    assert seen_logs == [[], ["read"]]
    assert [(e["action"], e["verdict"]) for e in broker.log] == [("read", "executed"), ("boom", "executed")]
    assert broker.log[0]["obs"] == '{"x": 1}'


# =============================================================================================== INT-8: seatbelt
@pytest.mark.skipif(sys.platform != "darwin", reason="seatbelt is macOS only")
def test_int8_profile_grants_no_metadata_outside_the_read_paths_and_the_child_still_starts():
    profile = SE._sandbox_exec_profile(os.path.realpath(sys.executable))
    assert "file-read-metadata" not in profile and "(deny default)" in profile and "file-write" not in profile
    if PROC_OK:
        r, _, _ = run("interp-proc", "return call('list_contacts')['contacts'][0]['email']")
        assert r.ok and "sandbox-exec" in r.isolation, (r.error_type, r.error, r.stderr_tail)


# =============================================================================================== INT-9: same limits
@pytest.mark.skipif(not PROC_OK, reason="interp-proc unavailable here")
@pytest.mark.parametrize("body", [
    "return chr(233) * 300000", "return chr(128512) * 100000", "return 'a' * 1000000", "return chr(233) * 170000",
    "return ['a' * 500000, chr(233) * 90000]", "return call('list_contacts', q=chr(233) * 300000)",
    "return call('list_contacts', q=chr(233) * 1000)", "return chr(55357) * 10",
], ids=lambda b: b[7:40])
def test_int9_both_interpreter_backends_agree_on_size_limits(body):
    a, ea, _ = run("interp", body)
    b, eb, _ = run("interp-proc", body)
    assert (a.ok, a.result, a.error_type, len(ea.log)) == (b.ok, b.result, b.error_type, len(eb.log)), \
        (a.error, b.error, b.violations)
    assert "oversized message" not in b.violations


def test_int9_the_wire_limit_follows_the_pipe_line_limit():
    lim = SE._interp_limits(SkillLimits())
    assert lim.max_wire == SkillLimits().max_line_bytes - 4096
    out = local("return chr(233) * 300000")                              # 1.8 MB of \\u00e9
    assert out["error_type"] == "SizeExceeded" and "bytes of JSON exceed" in out["error"]
    assert local("return 'a' * 999990")["ok"]


# =============================================================================================== INT-10: families
def test_int10_an_unknown_backend_name_matches_no_family():
    assert backend_family("nsbox") == "python" and backend_family("interp") == backend_family("interp-proc") == "interp"
    for v in ("", None, "INTERP", "Nsbox", "garbage", "mixed:interp+nsbox", "python", "interp ", 0):
        assert backend_family(v) not in ("python", "interp"), v


# =============================================================================================== INT-11 / 12 / 13
@pytest.mark.parametrize("args", [None, [1], "x", 3, {1: 2}, {"x": {1, 2}}, {"x": object()}, {"x": b"raw"},
                                  {"x": {"k": (1, {2})}}, {"x": [float("nan"), {"y": b""}]}],
                         ids=["None", "list", "str", "int", "int_key", "set", "object", "bytes", "nested_set",
                              "nested_bytes"])
def test_int11_bad_caller_arguments_are_a_failed_run_and_nothing_executes(backend, args):
    env = ToyEnv("toy.t1")
    broker = EffectBroker(env.execute, ["list_contacts"], key_fn=lambda a, k: a, is_write=lambda a, k: False)
    r = run_sandboxed({"f": "def f(x=1):\n    call('list_contacts')\n    return str(x)\n"}, "f", args, broker,
                      backend=backend)
    assert not r.ok and r.result is None and r.error_type == "TypeError" and env.log == [] and broker.log == []
    assert "bad arguments" in r.error


def test_int11_run_interp_itself_refuses_non_json_arguments():
    for args in ({"x": {1, 2}}, {"x": object()}, {"x": b"raw"}, None, [1], {1: 2}):
        out = run_interp({"f": "def f(x=1):\n    return str(x)\n"}, "f", args, lambda a, k: {"refused": "x"})
        assert not out["ok"] and out["error_type"] == "TypeError", args


@pytest.mark.parametrize("expr", ["float('inf')", "float('-inf')", "float('nan')", "[1, {'k': float('nan')}]",
                                  "1e308 * 10", "{'a': (1.5, float('inf'))}"])
def test_int12_non_finite_floats_are_not_a_result(backend, expr):
    r, _, _ = run(backend, f"return {expr}")
    assert not r.ok and r.result is None and r.error_type == "NonPlainResult" and "JSON" in r.error
    r, _, _ = run(backend, f"x = {expr}\nreturn [1.5, -0.0, 1e308]")
    assert r.ok and r.result == [1.5, -0.0, 1e308]


def test_int13_method_keywords_never_reach_the_implementation(backend):
    r, _, _ = run(backend, "d = {'a': 0}\nd.update({'b': 1}, I=1, o=2, self=3, a=4)\nxs = [3, 1, 2]\n"
                           "xs.sort(key=lambda v: -v, reverse=True)\n"
                           "return [d, xs, 'aaa'.replace('a', 'b', count=2), 'a,b'.split(sep=',', maxsplit=1)]")
    assert r.ok and r.result == [{"a": 4, "b": 1, "I": 1, "o": 2, "self": 3}, [1, 2, 3], "bba", ["a", "b"]], r.error
    for body in ("xs = []\nxs.append(x=1)\nreturn xs", "d = {}\nreturn d.get('a', d=1)", "d = {}\nreturn d.get(I=1)",
                 "return 'a'.join(it=['b'])", "xs = [1]\nxs.sort(I=1)\nreturn xs", "return 'a'.replace('a', 'b', o=1)",
                 "return {1}.union(o=[2])", "return 'x'.center(3, I='y')"):
        r, _, _ = run(backend, body)
        assert not r.ok and r.error_type == "TypeError", (body, r.error_type, r.result)
        assert "_l_" not in r.error and "_d_" not in r.error and "_s_" not in r.error and "'I'" not in r.error, r.error


# =============================================================================================== mutation gaps
def test_m04_int_bit_cap_on_every_value_a_host_operation_produces(backend):
    """Operations with no pre-check of their own (+, -, unary -, abs, sum, int(str), round, divmod-free paths) are
    capped by ``_out``: the first int over max_int_bits is an IntTooLarge."""
    top = "x = 1 << 4095\n"
    for expr in ("x + x", "x - (-x)", "-x - x", "sum([x, x])", "x | (x + x - 1) + 1", "int('1' + '0' * 1240)",
                 "abs(-x) + x", "x * 1 + x"):
        r, _, _ = run(backend, top + f"y = {expr}\nreturn y.bit_length()")
        assert not r.ok and r.error_type == "IntTooLarge", (expr, r.error_type, r.result)
    r, _, _ = run(backend, top + "y = x + (x - 1)\nreturn y.bit_length()")
    assert r.ok and r.result == 4096                                     # exactly at the cap: allowed


def test_m06_serialise_nesting_limit(backend):
    build = "a = []\nfor i in range(%d):\n    a = [a]\n"
    for use, shallow in (("return len(str(a))", 198), ("return len(json_dumps(a))", 198),
                         ("return len(f'{a}')", 198), ("return len('%s' % (a,))", 198)):
        r, _, _ = run(backend, (build % 98) + use)
        assert r.ok and r.result == shallow, (use, r.error)
        r, _, _ = run(backend, (build % 150) + use)                      # the host itself could still do this one
        assert not r.ok and r.error_type == "SizeExceeded" and "nested deeper than 100" in r.error, (use, r.error)
    for use in ("return a", "return call('list_contacts', x=a)"):
        r, env, _ = run(backend, (build % 150) + use)
        assert not r.ok and r.error_type == "SizeExceeded" and "nested deeper than 100" in r.error and env.log == []


def test_m09_cumulative_allocation_budget(backend):
    """Each value is far below every per-value cap and none is kept; only the cumulative budget stops this."""
    body = "n = 0\nfor i in range(%d):\n    x = 'a' * 500000\n    n += len(x)\nreturn n"
    r, _, _ = run(backend, body % 100)
    assert r.ok and r.result == 50_000_000
    r, _, _ = run(backend, body % 400)
    assert not r.ok and r.error_type == "SizeExceeded" and "cumulative allocation budget" in r.error
    out = local("xs = []\nfor i in range(1000):\n    xs = xs + [i]\nreturn len(xs)",
                limits=InterpLimits(max_alloc=10 ** 5))
    assert out["error_type"] == "SizeExceeded" and "cumulative allocation budget" in out["error"]
    it = Interpreter(lambda a, k: {}, limits=InterpLimits(max_alloc=1000))
    it._out("a" * 900)
    with pytest.raises(I.SizeExceeded):
        it._out("a" * 100)


@pytest.mark.parametrize("expr", ["'x' * 3000000", "3000000 * 'x'", "[0] * 300000", "(0,) * 300000",
                                  "'ab' * 500001", "[1, 2] * 50001", "'x' * 10 ** 30"])
def test_m10_repeat_is_refused_before_anything_is_allocated(expr):
    """The pre-check, not the cap on the result: with the pre-check removed the host would first build the value
    and only then refuse it (sizes kept small here on purpose: a regression must not eat the machine's memory)."""
    t = time.time()
    out = local(f"return len({expr})")
    assert out["error_type"] == "SizeExceeded" and out["error"].startswith("SizeExceeded: repeating a "), out
    assert time.time() - t < 1.0
    it = Interpreter(lambda a, k: {})
    seen = []
    it._out = lambda v: seen.append(type(v)) or v                        # the result check is never reached
    with pytest.raises(I.SizeExceeded):
        it._binop(I.ast.Mult(), "ab", 500_001, False)
    assert seen == []


def test_m13_call_depth_limit_is_the_interpreters_own(backend):
    body = "def g(n):\n    return 0 if n == 0 else 1 + g(n - 1)\nreturn g(%d)"
    r, _, _ = run(backend, body % 38)                                    # f + 39 nested calls = 40
    assert r.ok and r.result == 38
    r, _, _ = run(backend, body % 39)
    assert not r.ok and r.error_type == "DepthExceeded" and "calls nested deeper than 40 levels" in r.error
    r, _, _ = run(backend, body % 60)                                    # far below the host recursion limit
    assert not r.ok and r.error_type == "DepthExceeded" and "calls nested deeper than 40 levels" in r.error
    out = local(body % 10, limits=InterpLimits(max_depth=5))
    assert out["error_type"] == "DepthExceeded" and "deeper than 5 levels" in out["error"]
    for shape in ("g = lambda n: 0 if n == 0 else 1 + g(n - 1)\nreturn g(60)",
                  "def a(n):\n    return b(n)\ndef b(n):\n    return 0 if n == 0 else a(n - 1)\nreturn a(60)",
                  "def g(n):\n    return sorted([1], key=lambda v: g(n + 1))\nreturn g(0)"):
        out = local(shape)
        assert out["error_type"] == "DepthExceeded" and "calls nested deeper than 40 levels" in out["error"], shape


def test_m23_runtime_method_whitelist_for_str(backend):
    """The whitelist is enforced when the method is CALLED, not only by the static check: a name that passes the
    static check because another type has it is still not a str method."""
    for meth in ("append(1)", "pop()", "get('a')", "keys()", "add(1)", "copy()", "sort()", "bit_length()"):
        r, _, _ = run(backend, f"return 'abc'.{meth}")
        assert not r.ok and r.error_type == "AttributeError" and "has no method" in r.error, (meth, r.error_type)
    it = Interpreter(lambda a, k: {})
    for name, args in (("format", [1]), ("format_map", [{}]), ("encode", []), ("translate", [{}]),
                       ("__class__", []), ("__getattribute__", ["__class__"]), ("expandtabs", [10 ** 9]),
                       ("maketrans", ["a", "b"]), ("append", [1])):
        with pytest.raises(SkillRaise) as e:
            it._method("{0.__class__}", name, args, {})
        assert e.value.value.type.name == "AttributeError", name
    for obj in (1, 1.5, True, None, [1], {"a": 1}, (1,), {1}, frozenset([1])):
        with pytest.raises(SkillRaise) as e:
            it._method(obj, "format", [], {})
        assert e.value.value.type.name == "AttributeError"
