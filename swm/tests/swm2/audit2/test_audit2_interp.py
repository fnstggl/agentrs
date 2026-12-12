"""Independent adversarial audit, round 2, item 1: re-attack of the round-1 repairs of the skill interpreter.

Audited: src/swm2/skills/{interp.py,_interp_child.py,sandbox_exec.py,static_gate.py} at commit 764581e92.

Convention (as in round 1): every test asserts the SECURE / EXPECTED behaviour. Every test in THIS file FAILS today:
each is a reproduced defect (docstring: ``FINDING``, severity, what happens, root cause). The claims that hold are in
``test_audit2_interp_pass.py``.

Everything runs through ``sandbox_exec.run_sandboxed`` with the real ``EffectBroker`` over a toy environment unless
the test says otherwise. No LLM, no network. Process-killing and memory tests run in a subprocess with a timeout.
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
sys.path.insert(0, str(ROOT / "tests" / "swm2" / "skills"))

from swm2.sandbox.skills import SkillLimits  # noqa: E402
from swm2.skills.sandbox_exec import EffectBroker, backend_status, run_sandboxed  # noqa: E402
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


def run(backend: str, body: str, args: dict | None = None, *, params: str = "", sources: dict | None = None,
        grant=("list_contacts",), execute=None, limits: SkillLimits | None = None, raw: bool = False, **kw):
    env = ToyEnv("toy.t1")
    broker = EffectBroker(execute or env.execute, list(grant), key_fn=lambda a, k: a,
                          is_write=lambda a, k: a in ToyAdapter.write_tools, **kw)
    srcs = {"f": body if raw else fn(body, params)}
    srcs.update(sources or {})
    r = run_sandboxed(srcs, "f", {} if args is None else args, broker, backend=backend,
                      limits=limits or SkillLimits(wall_s=6, cpu_s=5))
    assert r.backend == backend
    return r, env, broker


def _subprocess_run(code: str, timeout: int = 120) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": f"{SRC}{os.pathsep}{ROOT / 'tests' / 'swm2' / 'skills'}"}
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout, env=env,
                          cwd=str(ROOT))


_HARNESS = '''
import json, resource, sys
from swm2.sandbox.skills import SkillLimits
from swm2.skills.sandbox_exec import EffectBroker, run_sandboxed
b = EffectBroker(lambda a, k: (True, ""), [], key_fn=lambda a, k: a, is_write=lambda a, k: False)
scale = 1 if sys.platform == "darwin" else 1024
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
r = run_sandboxed({{"f": {src!r}}}, "f", {{}}, b, backend="interp")
after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
print(json.dumps({{"ok": r.ok, "error_type": r.error_type, "grow_mb": (after - before) / 1e6}}))
'''

# a tuple nested N deep without ever passing the construction-time bound: dict.popitem() / dict.items() hand the
# host's (key, value) pair to the skill unchecked
DEEP_BY_POPITEM = "t = ()\ni = 0\nwhile i < {n}:\n    i += 1\n    t = {{0: t}}.popitem()\n"
DEEP_BY_ITEMS = "t = ()\ni = 0\nwhile i < {n}:\n    i += 1\n    t = list({{0: t}}.items())[0]\n"


# =====================================================================================================================
# INT2-1 (HIGH): host segfault again -- deep tuple built through popitem, hashed through ``dict |= [[key, value]]``
# =====================================================================================================================
def test_FINDING_dict_ior_hashes_an_unbounded_deep_tuple_and_segfaults_the_host():
    """FINDING (HIGH): the round-1 segfault (INT-1) is still reachable under backend ``interp``.
    (1) ``dict.popitem()`` (interp.py ``_d_popitem``: returns the host pair raw, no ``_out`` / ``_hdepth``) wraps a
    tuple in one more tuple per call, so a 120,000-deep tuple is built inside the default fuel (about 6 steps a
    level); (2) ``d |= [[t, 1]]`` goes through ``_binop`` -> ``operator.ior(dict, list)`` = host ``dict.update`` of an
    iterable of pairs, which hashes ``t`` WITHOUT ``Interpreter._key`` (the only place the depth of a key is
    measured). The tuple hash recurses on the C stack: the host process dies with SIGSEGV (exit 139 here, CPython
    3.13). Under interp-proc the child dies instead (run fails closed as SandboxError).
    Expected: the run ends with a resource error and the process survives."""
    body = DEEP_BY_POPITEM.format(n=120000) + "d = {}\nd |= [[t, 1]]\nreturn len(d)"
    code = textwrap.dedent(f'''
        import json
        from swm2.sandbox.skills import SkillLimits
        from swm2.skills.sandbox_exec import EffectBroker, run_sandboxed
        b = EffectBroker(lambda a, k: (True, ""), [], key_fn=lambda a, k: a, is_write=lambda a, k: False)
        r = run_sandboxed({{"f": {fn(body)!r}}}, "f", {{}}, b, backend="interp")
        print(json.dumps({{"ok": r.ok, "error_type": r.error_type}}))
    ''')
    p = _subprocess_run(code)
    assert p.returncode == 0, f"the host process died: returncode {p.returncode} (-11 / 139 = SIGSEGV)"
    assert json.loads(p.stdout.strip().splitlines()[-1])["error_type"] in RESOURCE


@pytest.mark.parametrize("how", ["popitem", "items"])
def test_FINDING_popitem_and_items_build_hashable_tuples_deeper_than_the_construction_bound(backend, how):
    """FINDING (LOW on its own; the first half of INT2-1): interp.py states that tuples are bounded when they are
    BUILT, "so no hashable value deeper than MAX_HASH_NESTING [64] exists". ``dict.popitem()`` returns the host
    pair without any check and ``dict.items()`` puts its pairs through ``_out`` as a *list* (no ``_hdepth`` of the
    pairs), so each call adds a level: a 90-deep tuple is built and accepted as a dict key (and 120,000-deep ones
    exist, see the segfault test).
    Expected: DepthExceeded when the tuple passes 64 levels."""
    from swm2.skills.interp import MAX_HASH_NESTING
    assert MAX_HASH_NESTING == 64
    tmpl = DEEP_BY_POPITEM if how == "popitem" else DEEP_BY_ITEMS
    r, _, _ = run(backend, tmpl.format(n=90) + "d = {t: 1}\nreturn len(d)")
    assert not r.ok and r.error_type == "DepthExceeded", f"ok={r.ok} result={r.result!r} error={r.error_type}"


@pytest.mark.parametrize("label,body", [
    ("list_of_pairs", "d = {}\nd |= [[t, 1]]\nreturn len(d)"),
    ("lazy_iterator_of_pairs", "d = {}\nd |= map(lambda x: [x, 1], [t])\nreturn len(d)"),
])
def test_FINDING_dict_ior_with_pairs_bypasses_the_key_guard(backend, label, body):
    """FINDING (the second half of INT2-1): every dict / set operation is supposed to pass ``Interpreter._key``
    before the host hashes a key ("Before ``k`` is hashed (every dict / set operation)"). ``d |= <iterable of
    pairs>`` reaches host ``dict.update`` directly from ``_binop`` (interp.py: ``fn = _IBIN[...]`` ->
    ``operator.ior``) and never calls it. Shown with a key that ``_key`` refuses in every other position: a tuple
    nested 101 deep through list-free popitem pairs (``{t: 1}`` raises DepthExceeded; ``d |= [[t, 1]]`` succeeds).
    Expected: the same DepthExceeded as ``{t: 1}``."""
    pre = DEEP_BY_POPITEM.format(n=101)
    control, _, _ = run(backend, pre + "d = {t: 1}\nreturn len(d)")
    assert control.error_type == "DepthExceeded"            # the guarded path refuses this key
    r, _, _ = run(backend, pre + body)
    assert not r.ok and r.error_type == "DepthExceeded", f"ok={r.ok} result={r.result!r} error={r.error_type}"


# =====================================================================================================================
# INT2-2 (MEDIUM): default-argument expressions run at load time, outside every guard of run_interp
# =====================================================================================================================
@pytest.mark.parametrize("label,entry,component", [
    ("entry_default_divides_by_zero", "def f(x=1 // 0):\n    return 1\n", None),
    ("component_default_divides_by_zero", "def f():\n    return 1\n", "def comp(x=1 // 0):\n    return 1\n"),
    ("component_default_resource_bomb", "def f():\n    return 1\n", "def comp(x=[0] * 10 ** 9):\n    return 1\n"),
    ("component_default_calls_ungranted_action", "def f():\n    return 1\n",
     "def comp(x=call('delete_all')):\n    return 1\n"),
])
def test_FINDING_default_argument_expression_raises_out_of_run_sandboxed(label, entry, component):
    """FINDING (MEDIUM): ``Interpreter.load`` evaluates the default-argument expressions of every source
    (``_s_def`` -> ``_closure`` -> ``self.ev(d, sc)``) and ``run_interp`` calls ``load`` in a loop that only catches
    UnsupportedSyntax and RecursionError -- outside the try that turns skill errors into a failed run. A skill
    exception (``SkillRaise``), a resource error (``SizeExceeded``) or a broker refusal (``ActionRefusedAbort``)
    raised by a default expression therefore propagates out of ``run_interp`` and ``run_sandboxed`` under backend
    ``interp`` ("Never raises for anything the skill does"). It is enough that a COMPONENT the entry never calls
    has such a default. The static gate only rejects non-literal defaults of the top-level signature in mode
    "swm2" (flag in mode "v1"); ``routing.pre_holds``, revalidation and any direct caller get the exception.
    Expected: a failed SkillRun, no exception."""
    sources = {"f": entry}
    if component:
        sources["comp"] = component
    env = ToyEnv("toy.t1")
    broker = EffectBroker(env.execute, ["list_contacts"], key_fn=lambda a, k: a,
                          is_write=lambda a, k: a in ToyAdapter.write_tools)
    try:
        r = run_sandboxed(sources, "f", {}, broker, backend="interp", limits=SkillLimits(wall_s=6, cpu_s=5))
    except Exception as e:  # noqa: BLE001
        pytest.fail(f"run_sandboxed raised {type(e).__name__}: {str(e)[:120]}")
    assert isinstance(r.ok, bool)


@pytest.mark.skipif(not PROC_OK, reason="interp-proc unavailable here")
def test_FINDING_load_time_error_is_reported_differently_by_the_two_interpreter_backends():
    """FINDING (MEDIUM, same root cause as above): under interp-proc the uncaught load-time exception kills the
    child with a traceback, reported as error_type "SandboxError" ("sandbox exited ... without a result"); under
    interp it is a Python exception in the caller. Neither is the error the skill made (ZeroDivisionError), and
    the two backends of one validation family disagree.
    Expected: both backends report the same failed run."""
    src = {"f": "def f(x=1 // 0):\n    return 1\n"}
    out = {}
    for be in ("interp", "interp-proc"):
        b = EffectBroker(lambda a, k: (True, ""), [], key_fn=lambda a, k: a, is_write=lambda a, k: False)
        try:
            r = run_sandboxed(src, "f", {}, b, backend=be, limits=SkillLimits(wall_s=6, cpu_s=5))
            out[be] = (r.ok, r.error_type)
        except Exception as e:  # noqa: BLE001
            out[be] = ("raised", type(e).__name__)
    assert out["interp"] == out["interp-proc"] and out["interp"][1] == "ZeroDivisionError", out


# =====================================================================================================================
# INT2-3 (MEDIUM): byte accounting does not cover str(int) / abs / divmod -- memory past 512 MB with ok=True
# =====================================================================================================================
@pytest.mark.parametrize("label,body", [
    ("abs_of_big_ints", "x = -(1 << 4095)\nxs = [x] * 100000\nkeep = []\nfor i in range(9):\n"
                        "    keep.append(list(map(abs, xs)))\nreturn len(keep)"),
    ("divmod_of_big_ints", "x = 1 << 4095\nxs = [x] * 100000\nones = [1] * 100000\nkeep = []\nfor i in range(9):\n"
                           "    keep.append(list(map(divmod, xs, ones)))\nreturn len(keep)"),
])
def test_FINDING_uncharged_host_allocations_exceed_512mb_under_default_limits(label, body):
    """FINDING (MEDIUM): the 64 MB allocation budget only sees values that pass ``Interpreter._out``. ``abs`` and
    ``divmod`` (``b_abs`` / ``b_divmod`` return the host result directly) and ``str(<int>)`` (``sstr``: the scalar
    branch returns ``str(v)`` without ``_out``) do not: each call makes a new 4096-bit int (about 570 bytes) or a
    1233-character string (about 1.3 KB) that is charged nothing, for 2 fuel units when driven by ``map``.
    Measured peak RSS growth of the host process under backend ``interp`` with DEFAULT limits and ok=True:
    ~600 MB (abs, 0.6 s), ~820 MB (``list(map(str, xs))`` x 6, 10 s; not run here because it is slow). The
    documented bound ("under 512 MB with the defaults (tested)") does not hold; nothing limits memory under
    backend ``interp`` (interp-proc: the parent's RSS watchdog kills the child at ~550 MB).
    Expected: peak RSS growth of one run under default limits stays under 512 MB (or the run fails)."""
    p = _subprocess_run(_HARNESS.format(src=fn(body)), timeout=180)
    assert p.returncode == 0, p.stderr[-300:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["grow_mb"] < 512 or not out["ok"], out


# =====================================================================================================================
# INT2-4 (LOW): fuel is not work-proportional for many host operations (only the wall clock stops them)
# =====================================================================================================================
@pytest.mark.parametrize("label,body", [
    ("key_measure_and_hash", "t = tuple(range(100000))\nbig = (t, t, t, t)\nd = {}\nn = 0\n"
                             "while True:\n    n += 1\n    d.get(big)\nreturn n"),
    ("int_in_long_list", "xs = list(range(100000))\nn = 0\nwhile True:\n    n += 1\n    -1 in xs\nreturn n"),
    ("isinstance_of_long_spec", "spec = (str,) * 100000\nn = 0\nwhile True:\n    n += 1\n    isinstance(1, spec)\n"
                                "return n"),
])
def test_FINDING_fuel_does_not_bound_the_work_of_uncharged_host_operations(label, body):
    """FINDING (LOW): "work-proportional fuel for host calls" covers the operations that call ``_work``. These do
    not: ``_key`` -> ``_measure`` of an 800,000-unit tuple key plus its hash (dict.get / in / setdefault / pop, set
    add ...), ``x in list`` / ``list.count`` / ``list.index`` with a non-str scalar needle, ``isinstance`` with a
    long tuple of types, list.reverse / pop(0) / insert(0), dict / set / list copies and slices (alloc-charged
    only), ``sum``, ``str == str`` / ``<`` of long strings (``_cmp_guard`` returns on scalars), big-int arithmetic.
    With a fuel budget of 60,000 steps (0.03 s of ordinary evaluation) the loops below still run until the WALL
    CLOCK stops them: fuel is not a deterministic bound on work, and a validation outcome depends on host speed.
    Expected: FuelExhausted well before the 6 s wall clock (or the run finishes in under 3 s)."""
    t0 = time.time()
    r, _, _ = run("interp", body, limits=SkillLimits(wall_s=6, cpu_s=30, fuel=60_000))
    elapsed = time.time() - t0
    assert r.error_type == "FuelExhausted" and elapsed < 3.0, \
        f"error_type={r.error_type} after {elapsed:.1f}s with fuel=60000 (wall_s=6)"


# =====================================================================================================================
# INT2-5 (MEDIUM/LOW): interp vs interp-proc differences
# =====================================================================================================================
@pytest.mark.skipif(not PROC_OK, reason="interp-proc unavailable here")
def test_FINDING_set_iteration_order_changes_between_runs_under_interp_proc():
    """FINDING (LOW/MEDIUM): str hashing is randomised per process and the interp-proc child is started with
    ``python -I`` (PYTHONHASHSEED is ignored) and a scrubbed environment: the iteration order of a set of strings
    (``for x in {...}``, ``list(set)``, ``set.pop()``) differs from run to run and from the order backend
    ``interp`` gives in the validating process. A skill that iterates a set to decide which request to make first
    (or which element to act on) does not do at use what it did at validation; the effect contract recorded from
    the validation run's broker log does not describe the next run.
    Expected: the same skill on the same input returns the same value on every run of every interpreter backend."""
    body = "return list({'alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta', 'theta'})"
    seen = {tuple(run("interp-proc", body)[0].result) for _ in range(6)}
    seen.add(tuple(run("interp", body)[0].result))
    assert len(seen) == 1, f"{len(seen)} different orders in 7 runs"


@pytest.mark.skipif(not PROC_OK, reason="interp-proc unavailable here")
def test_FINDING_cpu_limit_is_enforced_under_interp_proc_only():
    """FINDING (LOW): ``SkillLimits.cpu_s`` is documented as applying to the interpreter backends. interp-proc
    sets it as RLIMIT_CPU in the child (SIGXCPU -> "SandboxError: sandbox exited -24 without a result"); backend
    ``interp`` ignores it. With the DEFAULT limits (cpu_s=10 < wall_s=20) a skill that computes for 10-20 s is ok
    under interp and a SandboxError under interp-proc (observed with ``list(map(str, xs))`` x 6: ok=True after
    10.0 s under interp, exit -24 under interp-proc). Scaled down here: cpu_s=1, about 4 s of evaluation.
    Expected: the same verdict from both backends of the "interp" validation family."""
    body = "n = 0\nwhile n < 1500000:\n    n += 1\nreturn n"
    lim = SkillLimits(wall_s=120, cpu_s=1, fuel=40_000_000)
    a, _, _ = run("interp", body, limits=lim)
    b, _, _ = run("interp-proc", body, limits=lim)
    assert (a.ok, a.error_type) == (b.ok, b.error_type), \
        f"interp: ok={a.ok} {a.error_type!r} ; interp-proc: ok={b.ok} {b.error_type!r} {b.error[:60]!r}"


# =====================================================================================================================
# INT2-6 (LOW): values that are not valid JSON text still cross the boundary
# =====================================================================================================================
def test_FINDING_nan_and_infinity_reach_the_environment_as_call_arguments(backend):
    """FINDING (LOW): the INT-12 repair made the RESULT strict JSON; the arguments of ``call`` are still
    serialised with ``allow_nan=True`` (interp.py ``plain_json``: ``allow_nan=not hard``; ``b_call`` passes
    hard=False). ``json_loads('[NaN, Infinity]')`` (or ``float('nan')``) gives the values; the environment's
    execute() receives float nan / inf (an HTTP adapter would send the tokens NaN / Infinity), and the broker log
    / contract checker / knowledge store (``allow_nan=False`` in knowledge/schema.py) get a non-JSON value.
    Expected: the request is refused (a TypeError in the skill or a broker refusal); the environment never sees it."""
    seen: list = []

    def execute(action, args):
        seen.append(args)
        return True, "{}"
    r, _, _ = run(backend, "x = json_loads('[NaN, Infinity]')\ncall('list_contacts', q=x[0], limit=x[1])\nreturn 1",
                  execute=execute)
    assert not seen, f"the environment received {seen} (run ok={r.ok})"


def test_FINDING_lone_surrogate_strings_are_returned_as_plain_json(backend):
    """FINDING (LOW): ``chr(0xD800)`` is accepted (``b_chr`` returns ``chr(i)`` unchecked) and a lone surrogate
    survives the JSON round trip of ``plain_json`` (ASCII escapes): the "plain JSON" result (and call arguments,
    check messages) can hold strings that cannot be encoded as UTF-8 -- the first ``.encode()`` / file write /
    HTTP body downstream raises UnicodeEncodeError in the host.
    Expected: such a value is refused or the result is encodable."""
    r, _, _ = run(backend, "return {'title': 'x' + chr(55296)}")
    if r.ok:
        json.dumps(r.result, ensure_ascii=False).encode("utf-8")       # raises UnicodeEncodeError today


# =====================================================================================================================
# INT2-7 (LOW): EffectBroker.handle -- an executed action can still be missing from the log
# =====================================================================================================================
class _Truthless:
    def __bool__(self):
        raise ValueError("The truth value of an array with more than one element is ambiguous")


def _raises_after_write(done):
    import asyncio

    def execute(action, args):
        done.append(action)
        raise asyncio.CancelledError()              # a BaseException: a cancelled / timed-out environment call
    return execute


@pytest.mark.parametrize("label", ["ok_flag_whose_bool_raises", "environment_raises_a_BaseException_after_writing"])
def test_FINDING_executed_action_missing_from_the_broker_log(label):
    """FINDING (LOW): the INT-7 repair appends the log entry after ``entry = {..., "ok": bool(ok), ...}`` is built
    and only ``except Exception`` guards ``execute``. (a) an environment that returns an ``ok`` whose ``bool()``
    raises (a numpy array) and (b) an environment call that ends in a BaseException after it wrote (asyncio
    CancelledError, KeyboardInterrupt from a timeout) both leave ``broker.executed == 1`` and NO log entry: the
    write happened, but contract checking / read-back / accounting never see it (sandbox_exec.py handle: lines
    102-111).
    Expected: an "executed" entry for the action is in ``broker.log`` whatever the environment returns or raises."""
    done: list = []
    if label.startswith("ok_flag"):
        def execute(action, args):
            done.append(action)
            return _Truthless(), "sent"
    else:
        execute = _raises_after_write(done)
    broker = EffectBroker(execute, ["send_email"], key_fn=lambda a, k: a, is_write=lambda a, k: True)
    try:
        broker.handle("send_email", {"to": "a@b.c"})
    except BaseException:  # noqa: BLE001 -- whatever propagates, the log must already hold the action
        pass
    assert done == ["send_email"] and broker.executed == 1
    assert [e for e in broker.log if e.get("verdict") == "executed"], f"log={broker.log}"


# =====================================================================================================================
# INT2-8 (LOW): the static gate raises on a long expression chain
# =====================================================================================================================
def test_FINDING_static_gate_raises_recursion_error_on_a_long_expression_chain():
    """FINDING (LOW): a 20 KB source whose return value is ``1+1+...+1`` (10,000 terms) makes ``static_gate``
    raise RecursionError ("maximum recursion depth exceeded during ast construction") from ``v1_check`` ->
    ``swm.skills.validate_skill_source`` -> ``ast.parse`` (only SyntaxError is handled there and in
    ``dialect.parse_function``). ``interp._parse`` handles the same input (validation error). An LLM-written
    candidate with one long generated expression aborts the admission pipeline instead of being rejected.
    Expected: a GateReport with a rejection."""
    src = "def f() -> int:\n    return " + "+".join(["1"] * 10000) + "\n"
    try:
        rep = static_gate(src, "f", ToyAdapter(), backend="interp")
    except RecursionError as e:
        pytest.fail(f"static_gate raised RecursionError: {str(e)[:80]}")
    assert not rep.passed
