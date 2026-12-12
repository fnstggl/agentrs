"""Regression tests of the repairs made after the SECOND independent audit of the skill interpreter
(results/swm3/audit2/part_interp.json; reproducers: tests/swm2/audit2/test_audit2_interp.py).

Each section names the finding. The tests here are deterministic: where a limit is exercised it is the fuel /
allocation COUNT that is asserted (with a wall clock far away), never a number of seconds.

  INT2-1   depth bounding is a property of the value representation (ITuple / IFrozen): a matrix of every
           construction route x every host operation that hashes, compares or recurses
  INT2-2   default arguments are evaluated inside the guarded run
  INT2-3/4 every dispatch entry has a cost model; allocation and work are charged for each of them
  INT2-5   deterministic set order; CPU-time limit under both interpreter backends
  INT2-6   NaN / Infinity / lone surrogates do not leave the interpreter
  INT2-7   the broker logs before it executes
  INT2-8   the static gate bounds the syntax tree
  watchdog the interp-proc memory watchdog fails closed and its overshoot is bounded
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import textwrap
import time
import tracemalloc
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
SRC = ROOT / "src"
sys.path.insert(0, str(HERE.parent))

import swm2.skills.interp as I  # noqa: E402
import swm2.skills.sandbox_exec as SE  # noqa: E402
from swm2.sandbox.skills import SkillLimits  # noqa: E402
from swm2.skills.interp import InterpLimits, Interpreter, check_source, run_interp  # noqa: E402
from swm2.skills.sandbox_exec import EffectBroker, backend_status, run_sandboxed  # noqa: E402
from swm2.skills.static_gate import static_gate  # noqa: E402

from swm2_skills_toy import ToyAdapter, ToyEnv  # noqa: E402

RESOURCE = {"FuelExhausted", "DepthExceeded", "SizeExceeded", "IntTooLarge", "DeadlineExceeded", "Timeout"}
PROC_OK = backend_status("interp-proc")[0]
FAR = 3600.0                                            # a wall clock that never decides a test


@pytest.fixture(params=["interp", "interp-proc"])
def backend(request):
    if request.param == "interp-proc" and not PROC_OK:
        pytest.skip("interp-proc unavailable here")
    return request.param


def fn(body: str, params: str = "", name: str = "f") -> str:
    return f"def {name}({params}):\n" + textwrap.indent(textwrap.dedent(body).strip("\n"), "    ") + "\n"


def run(backend: str, body: str, args=None, *, params: str = "", sources: dict | None = None,
        grant=("list_contacts",), execute=None, limits: SkillLimits | None = None, raw: bool = False, **kw):
    env = ToyEnv("toy.t1")
    broker = EffectBroker(execute or env.execute, list(grant), key_fn=lambda a, k: a,
                          is_write=lambda a, k: a in ToyAdapter.write_tools, **kw)
    srcs = {"f": body if raw else fn(body, params)}
    srcs.update(sources or {})
    r = run_sandboxed(srcs, "f", {} if args is None else args, broker, backend=backend,
                      limits=limits or SkillLimits(wall_s=60, cpu_s=30))
    return r, env, broker


def local(body: str, limits: InterpLimits | None = None, handle=None, args=None, params: str = "") -> dict:
    return run_interp({"f": fn(body, params)}, "f", args or {}, handle or (lambda a, k: {"refused": "no broker"}),
                      limits=limits)


def _subprocess(code: str, timeout: int = 300, env: dict | None = None) -> subprocess.CompletedProcess:
    e = {**os.environ, "PYTHONPATH": f"{SRC}{os.pathsep}{HERE.parent}", **(env or {})}
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout, env=e,
                          cwd=str(ROOT))


# =============================================================================================== INT2-1: the value
def _interp(**lim) -> Interpreter:
    base = dict(fuel=10 ** 12, max_alloc=10 ** 13, wall_s=FAR)
    base.update(lim)
    return Interpreter(lambda a, k: {"ok": True, "obs": "{}"}, limits=InterpLimits(**base))


def test_int2_1_a_tuple_records_depth_units_and_hash_when_it_is_built():
    it = _interp()
    a = it._tup((1, "x", 2.5))
    assert type(a) is I.ITuple and (a.hd, a.hn) == (1, 4) and a.hh == hash((1, "x", 2.5)) == hash(a)
    b = it._tup((a, a))
    assert (b.hd, b.hn) == (2, 3 + 2 * 4)                               # O(1) from the children's records
    fs = it._set([b, 7], frozen=True)
    assert type(fs) is I.IFrozen and (fs.hd, fs.hn) == (3, 3 + b.hn) and hash(fs) == fs.hh
    c = it._tup(([1], 2))                                               # holds a list: usable, not hashable
    assert c.hd == 1 and isinstance(c.hh, str)
    with pytest.raises(TypeError, match="unhashable"):
        hash(c)
    with pytest.raises(I.SkillRaise):
        it._key(c)


def test_int2_1_hashing_a_built_tuple_never_walks_it():
    """The hash of a nested key is the cached one: a dict lookup costs the same whatever the key holds."""
    it = _interp(max_deep=10 ** 9)
    t = it._tup(tuple(range(50_000)))
    for _ in range(5):
        t = it._tup((t, t))                                             # 1.6 M units, 5 levels
    calls = []
    real = I.ITuple.__hash__
    I.ITuple.__hash__ = lambda self: calls.append(1) or real(self)
    try:
        d = {}
        d[t] = 1
        assert d[t] == 1 and t in d
    finally:
        I.ITuple.__hash__ = real
    assert len(calls) == 3                                              # one cached read per operation, no recursion


def test_int2_1_a_host_tuple_is_never_a_value():
    it = _interp()
    assert type(it._out((1, 2))) is I.ITuple                            # what a host operation returns is converted
    with pytest.raises(I.InterpError):
        it._tup(((1, 2), 3))                                            # ... and never nested unconverted
    for raw in ((1, 2), frozenset([1]), {1}):
        with pytest.raises(I.InterpError):
            it._key(raw)                                                # a hash site fails closed on one
    with pytest.raises(I.InterpError):
        it._out({1, 2})


def test_int2_1_depth_and_size_limits_are_enforced_by_the_constructors():
    it = _interp()
    t = it._tup(())
    for _ in range(I.MAX_HASH_NESTING - 1):
        t = it._tup((t,))
    assert t.hd == I.MAX_HASH_NESTING
    for build in (lambda: it._tup((t,)), lambda: it._set([t], frozen=True)):
        with pytest.raises(I.DepthExceeded):
            build()
    small = _interp(max_deep=1000)
    u = small._tup(tuple(range(400)))
    v = small._tup((u, u))
    w = small._tup((v, v))                                              # aliasing: units double per level
    fs = small._setd({v: None, small._tup((v,)): None}, frozen=True)
    assert u.hn == 401 and v.hn == 3 + 2 * u.hn and w.hn == 3 + 2 * v.hn and fs.hn == 3 + v.hn + (2 + v.hn)
    for big in (w, fs):                                                 # refused wherever it would be compared:
        with pytest.raises(I.SizeExceeded):                             # O(1), from the record
            small._key(big)
        with pytest.raises(I.SizeExceeded):
            small._measure(big)
        with pytest.raises(I.SizeExceeded):
            small._set([big])


# ---- the matrix: every construction route x every host operation that hashes / compares / recurses
# Each route nests a value one more level per iteration, starting from a leaf: ``t`` (and an equal, distinct
# ``u``, so that comparisons cannot stop at identity).
ROUTES = {                                              # "@" is the variable that is nested one more level
    "literal": "@ = (@,)",
    "literal_pair": "@ = (0, @)",
    "comprehension": "@ = tuple([x for x in [@]])",
    "generator": "@ = tuple(x for x in [@])",
    "append_then_tuple": "xs = []\nxs.append(@)\n@ = tuple(xs)",
    "popitem": "@ = {0: @}.popitem()",
    "items": "@ = list({0: @}.items())[0]",
    "zip": "@ = list(zip([@]))[0]",
    "enumerate": "@ = list(enumerate([@]))[0]",
    "next_zip": "@ = next(iter(zip([@], [0])))",
    "varargs": "@ = g(@)",
    "concat": "@ = (@,) + ()",
    "repeat": "@ = (@,) * 1",
    "slice": "@ = (@, 0)[:1]",
    "tuple_of_slice": "@ = tuple([@, 0][:1])",
    "frozenset": "@ = frozenset([@])",
    "frozenset_method": "@ = frozenset().union([@])",
    "frozenset_op": "@ = frozenset([@]) | frozenset()",
    "tuple_in_frozenset": "@ = (frozenset([@]),)",
    "sorted": "@ = tuple(sorted([@]))",
    "reversed": "@ = tuple(reversed([@]))",
    "filter": "@ = tuple(filter(None, [(@,)]))[0]",
    "dict_keys": "@ = tuple({@: 0})",
    "dict_comp_key": "@ = tuple({k: 0 for k in [@]}.keys())",
    "set_pop": "s = {@}\n@ = (s.pop(),)",
    "unpack_star": "a, *b = [0, @]\n@ = tuple(b)",
    "exception_arg": "@ = (@,)\ntry:\n    raise ValueError(@)\nexcept ValueError as e:\n    pass",
    "partition_pair": "@ = (@,) + 'a-b'.partition('-')[:0]",
    "divmod_pair": "@ = (@,) + divmod(7, 2)[:0]",
}
G = "def g(*a):\n    return a\n"
# the operations: grouped by what the host does with the value
HASH_OPS = {
    "dict_literal": "return len({t: 1})", "dict_setitem": "d = {}\nd[t] = 1\nreturn len(d)",
    "dict_getitem": "d = {t: 1}\nreturn d[u]", "dict_get": "return {t: 1}.get(u)",
    "dict_in": "return u in {t: 1}", "dict_pop": "return {t: 1}.pop(u, 0)",
    "dict_setdefault": "return {t: 1}.setdefault(u, 2)", "dict_update_pairs": "d = {}\nd.update([[t, 1]])\nreturn len(d)",
    "dict_update_dict": "d = {}\nd.update({t: 1})\nreturn len(d)", "dict_ior_pairs": "d = {}\nd |= [[t, 1]]\nreturn len(d)",
    "dict_ior_lazy": "d = {}\nd |= map(lambda x: [x, 1], [t])\nreturn len(d)", "dict_ior_dict": "d = {}\nd |= {t: 1}\nreturn len(d)",
    "dict_or": "return len({t: 1} | {u: 2})", "dict_builtin_pairs": "return len(dict([[t, 1]]))",
    "dict_builtin_tuple_pairs": "return len(dict([(t, 1)]))", "dict_comp": "return len({k: 1 for k in [t, u]})",
    "dict_del": "d = {t: 1}\ndel d[u]\nreturn len(d)", "dict_star": "return len({**{t: 1}})",
    "dict_copy": "return len({t: 1}.copy())", "dict_items": "return len({t: 1}.items())",
    "dict_keys": "return len({t: 1}.keys())", "dict_values": "return len({1: t}.values())",
    "dict_popitem": "return len({t: 1}.popitem())", "dict_clear": "d = {t: 1}\nd.clear()\nreturn len(d)",
    "set_literal": "return len({t, u})", "set_builtin": "return len(set([t, u]))",
    "frozenset_builtin": "return len(frozenset([t, u]))", "set_comp": "return len({k for k in [t, u]})",
    "set_add": "s = set()\ns.add(t)\ns.add(u)\nreturn len(s)", "set_discard": "s = {t}\ns.discard(u)\nreturn len(s)",
    "set_remove": "s = {t}\ns.remove(u)\nreturn len(s)", "set_in": "return u in {t}", "set_pop": "return len([{t}.pop()])",
    "set_update": "s = set()\ns.update([t], [u])\nreturn len(s)", "set_copy": "return len({t}.copy())",
    "set_clear": "s = {t}\ns.clear()\nreturn len(s)",
    "set_union": "return len({t}.union([u]))", "set_intersection": "return len({t}.intersection([u]))",
    "set_difference": "return len({t}.difference([u]))",
    "set_symmetric_difference": "return len({t}.symmetric_difference([u]))",
    "set_issubset": "return {t}.issubset([u])", "set_issuperset": "return {t}.issuperset([u])",
    "set_isdisjoint": "return {t}.isdisjoint([u])",
    "set_or": "return len({t} | {u})", "set_and": "return len({t} & {u})", "set_sub": "return len({t} - {u})",
    "set_xor": "return len({t} ^ {u})", "set_ior": "s = {t}\ns |= {u}\nreturn len(s)",
    "set_iand": "s = {t}\ns &= {u}\nreturn len(s)", "set_isub": "s = {t}\ns -= {u}\nreturn len(s)",
    "set_ixor": "s = {t}\ns ^= {u}\nreturn len(s)", "set_eq": "return {t} == {u}", "set_le": "return {t} <= {u}",
    "set_lt": "return {t} < {u}", "frozenset_eq_set": "return frozenset([t]) == {u}",
    "frozenset_copy": "return len(frozenset([t]).copy())", "frozenset_union": "return len(frozenset([t]).union([u]))",
    "frozenset_intersection": "return len(frozenset([t]).intersection([u]))",
    "frozenset_difference": "return len(frozenset([t]).difference([u]))",
    "frozenset_symmetric_difference": "return len(frozenset([t]).symmetric_difference([u]))",
    "frozenset_issubset": "return frozenset([t]).issubset([u])",
    "frozenset_issuperset": "return frozenset([t]).issuperset([u])",
    "frozenset_isdisjoint": "return frozenset([t]).isdisjoint([u])",
    "frozenset_as_key": "return len({frozenset([t]): 1})",
}
COMPARE_OPS = {
    "eq": "return t == u", "ne": "return t != u", "lt": "return t < u", "le": "return t <= u", "gt": "return t > u",
    "ge": "return t >= u", "in_list": "return u in [t]", "not_in_list": "return u not in [t]",
    "in_tuple": "return u in (t,)", "in_lazy": "return u in iter([t])", "list_index": "return [t].index(u)",
    "list_count": "return [t].count(u)", "list_remove": "xs = [t]\nxs.remove(u)\nreturn len(xs)",
    "tuple_index": "return (t,).index(u)", "tuple_count": "return (t,).count(u)",
    "sorted": "return len(sorted([t, u]))", "sorted_key": "return len(sorted([1, 2], key=lambda i: t))",
    "list_sort": "xs = [t, u]\nxs.sort()\nreturn len(xs)", "min": "return len([min(t, u)])",
    "max": "return len([max([t, u])])", "max_key": "return max([1, 2], key=lambda i: u)",
    "list_eq": "return [t] == [u]", "dict_eq": "return {1: t} == {1: u}",
}
WALK_OPS = {
    "str": "return len(str(t))", "repr_fstring": "return len(f'{t!r}')", "fstring": "return len(f'{t}')",
    "percent": "return len('%s' % (t,))", "percent_r": "return len('%r' % [t])", "json_dumps": "return len(json_dumps(t))",
    "return": "return t", "call_arg": "call('list_contacts', q=t)\nreturn 1", "check_msg": "check(False, t)",
    "require_msg": "require(False, t)", "raise": "raise ValueError(t)", "assert_msg": "assert False, t",
    "isinstance_spec": "return isinstance(1, t)", "len": "return len(t)", "bool": "return bool(t)",
    "list": "return len(list(t))", "tuple": "return len(tuple(t))", "iter": "return len([x for x in t])",
    "any": "return any(t)", "all": "return all(t)", "sum": "return sum(t)", "join": "return ','.join(t)",
    "startswith": "return 'a'.startswith(t)", "unpack": "a, *b = t\nreturn len(b)", "getitem": "return len([t[0]])",
    "slice": "return len(t[:])", "concat": "return len(t + t)", "repeat": "return len(t * 2)", "drop": "t = None\nreturn 1",
}
ALL_OPS = {**HASH_OPS, **COMPARE_OPS, **WALK_OPS}
# what an operation on a value may end in: a result, the skill's own error, or a resource error -- never a crash of
# the host, never an interpreter defect
CLEAN = RESOURCE | {"", "TypeError", "ValueError", "KeyError", "IndexError", "NonPlainResult", "PostconditionFailed",
                    "PreconditionFailed", "AssertionError", "ToolError", "ActionRefused"}

_MATRIX = '''
import json, sys
from swm2.sandbox.skills import SkillLimits
from swm2.skills.sandbox_exec import EffectBroker, run_sandboxed
cases = json.loads(sys.stdin.read())
out = {}
for label, src in cases.items():
    b = EffectBroker(lambda a, k: (True, "{}"), ["list_contacts"], key_fn=lambda a, k: a, is_write=lambda a, k: False)
    r = run_sandboxed(src, "f", {}, b, backend="interp", limits=SkillLimits(wall_s=600, cpu_s=600))
    out[label] = [r.ok, r.error_type, r.error[:160]]
print(json.dumps(out))
'''


def _matrix(cases: dict[str, dict]) -> dict:
    env = {**os.environ, "PYTHONPATH": f"{SRC}{os.pathsep}{HERE.parent}"}
    p = subprocess.run([sys.executable, "-c", _MATRIX], input=json.dumps(cases), capture_output=True, text=True,
                       timeout=900, env=env, cwd=str(ROOT))
    assert p.returncode == 0, f"the host process died: returncode {p.returncode} (-11 = SIGSEGV)\n{p.stderr[-400:]}"
    return json.loads(p.stdout.strip().splitlines()[-1])


def _nest(route: str, levels: int, var: str) -> str:
    step = ROUTES[route].replace("@", var)
    return f"{var} = ()\ni = 0\nwhile i < {levels}:\n    i += 1\n" + textwrap.indent(step, "    ") + "\n"


def test_int2_1_every_route_adds_exactly_the_levels_the_matrix_assumes():
    for route in ROUTES:
        per_level = 2 if route == "tuple_in_frozenset" else 1
        it = _interp()
        it.load("g", G)
        it.load("f", fn(_nest(route, 5, "t") + "return t"))
        assert it.run("f", {}).hd == 1 + 5 * per_level, route     # the leaf () is one level


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_int2_1_no_route_builds_a_hashable_value_deeper_than_the_bound(route):
    """Every construction route stops at MAX_HASH_NESTING, at the level that would pass it -- with 100,000 levels
    asked for (enough to kill the host if one more unrecorded level were possible per iteration)."""
    out = _matrix({"deep": {"f": fn(_nest(route, 100_000, "t") + "return 1"), "g": G},
                   "at_bound": {"f": fn(_nest(route, 30, "t") + "return 1"), "g": G}})
    assert out["deep"][:2] == [False, "DepthExceeded"], out["deep"]
    assert out["at_bound"][0] is True, out["at_bound"]


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_int2_1_every_host_operation_is_safe_on_the_deepest_value_of_every_route(route):
    """The deepest value each route can build (two equal, distinct copies) through every operation that hashes,
    compares or walks: each ends in a result or a clean error; the host survives; no interpreter defect."""
    per_level = 2 if route == "tuple_in_frozenset" else 1
    levels = (I.MAX_HASH_NESTING - 2) // per_level
    pre = _nest(route, levels, "t") + _nest(route, levels, "u")
    out = _matrix({op: {"f": fn(pre + body), "g": G} for op, body in ALL_OPS.items()})
    bad = {op: v for op, v in out.items() if v[1] not in CLEAN}
    assert not bad, bad
    assert out["dict_literal"][0] and out["set_in"][0] and out["eq"][0], (out["dict_literal"], out["set_in"], out["eq"])


# values nested through MUTABLE containers cannot carry a trustworthy depth (aliases build them top-down), so they
# are bounded where they are walked; they are not hashable, and a tuple around them is not either
MUTABLE_CHAINS = {
    "list_bottom_up": "t = []\nu = []\nfor i in range(100000):\n    t = [t]\n    u = [u]\n",
    "list_top_down": "t = []\nu = []\na = t\nb = u\nfor i in range(100000):\n    n = []\n    a.append(n)\n    a = n\n"
                     "    n = []\n    b.append(n)\n    b = n\n",
    "dict_values": "t = {}\nu = {}\nfor i in range(100000):\n    t = {'k': t}\n    u = {'k': u}\n",
    "tuple_list_alternating": "t = ()\nu = ()\nfor i in range(50000):\n    t = ([t],)\n    u = ([u],)\n",
    "set_in_tuple_in_list": "t = []\nu = []\nfor i in range(50000):\n    t = [(t,)]\n    u = [(u,)]\n",
    "list_cycle": "t = []\nt.append(t)\nu = []\nu.append(u)\n",
    "tuple_around_cycle": "a = []\nt = (a,)\na.append(t)\nb = []\nu = (b,)\nb.append(u)\n",
    "json_loads": "t = json_loads('[' * 99 + ']' * 99)\nu = json_loads('[' * 99 + ']' * 99)\n",
    "observation": "t = call('list_contacts')\nu = call('list_contacts')\n",
}


_CHAIN_MATRIX = r"""
import json, sys, time
import swm2.skills.interp as I
job = json.loads(sys.stdin.read())
it = I.Interpreter(lambda a, k: {"ok": True, "obs": json.dumps({"contacts": [[1, [2]]]})},
                   limits=I.InterpLimits(fuel=10 ** 9, wall_s=600, max_alloc=10 ** 12))
I._reserve_stack(40)
it.load("mk", job["mk"])
pair = it.run("mk", {})                                  # the deep values, built ONCE
out = {}
for label, src in job["ops"].items():
    it.fuel, it.alloc_left, it.deadline, it.depth = 2_000_000, 64_000_000, time.monotonic() + 600, 0
    it.check_failures.clear()
    it.load("op", src)
    try:
        r = it._call_closure(it.globals["op"], list(pair), {})
        it.plain_json(r, "the value the skill returns", True)
        out[label] = [True, ""]
    except I.SkillRaise as e:
        out[label] = [False, e.value.type.name]
    except I.InterpError as e:
        out[label] = [False, e.error_type]
    except RecursionError:
        out[label] = [False, "DepthExceeded"]            # what run_interp reports for it
    except Exception as e:
        out[label] = [False, "InterpreterError: " + type(e).__name__]
print(json.dumps(out))
"""


@pytest.mark.parametrize("chain", sorted(MUTABLE_CHAINS))
def test_int2_1_every_host_operation_is_safe_on_deep_mutable_chains(chain):
    """100,000 levels through lists / dicts / alternating tuples, cycles, and what enters from outside: every
    operation ends in a result or a clean error, in a process that survives (the values are built once per chain
    and each operation is applied to them with a fresh budget)."""
    job = {"mk": fn(MUTABLE_CHAINS[chain] + "return [t, u]", name="mk"),
           "ops": {op: fn(body, "t, u", name="op") for op, body in ALL_OPS.items()}}
    env = {**os.environ, "PYTHONPATH": f"{SRC}{os.pathsep}{HERE.parent}"}
    p = subprocess.run([sys.executable, "-c", _CHAIN_MATRIX], input=json.dumps(job), capture_output=True, text=True,
                       timeout=900, env=env, cwd=str(ROOT))
    assert p.returncode == 0, f"the host process died: returncode {p.returncode} (-11 = SIGSEGV)\n{p.stderr[-600:]}"
    out = json.loads(p.stdout.strip().splitlines()[-1])
    bad = {op: v for op, v in out.items() if v[1] not in CLEAN}
    assert not bad, bad
    if chain in ("list_bottom_up", "list_top_down", "dict_values"):
        assert out["eq"][1] == "DepthExceeded" and out["dict_literal"][1] == "TypeError" and out["str"][1] in RESOURCE


def test_int2_1_deep_values_cannot_enter_through_arguments_observations_or_json(backend):
    deep = json.loads("[" * 150 + "]" * 150)
    r, _, _ = run(backend, "return 1", {"x": deep}, params="x")
    assert not r.ok and r.error_type in RESOURCE | {"TypeError"}
    r, _, _ = run(backend, "x = call('list_contacts')\nreturn 1", execute=lambda a, k: (True, "[" * 5000 + "]" * 5000))
    assert not r.ok or r.result == 1                                    # unparsable deep text stays a str
    r, _, _ = run(backend, "x = call('list_contacts')\nreturn 1", execute=lambda a, k: (True, deep))
    assert not r.ok and r.error_type in RESOURCE | {"ActionRefused"}
    r, _, _ = run(backend, "x = json_loads('[' * 150 + ']' * 150)\nreturn 1")
    assert not r.ok and r.error_type in RESOURCE


def test_int2_1_the_matrix_covers_every_method_that_takes_a_key_or_compares():
    """A method added to the dispatch tables without a row in the matrix fails here."""
    text = "\n".join(ALL_OPS.values())
    for t, names in I.METHODS.items():
        if t in (I.ISet, I.IFrozen, dict):
            for n in names:
                assert f".{n}(" in text, f"{t.__name__}.{n} has no operation in the INT2-1 matrix"
    for n in ("index", "count", "remove", "sort"):
        assert f".{n}(" in text
    for b in ("dict(", "set(", "frozenset(", "sorted(", "min(", "max(", "isinstance(", "json_dumps(", "str("):
        assert b in text


def test_int2_1_tuples_and_sets_behave_as_before(backend):
    body = '''
    t = (1, 'a', (2, 3))
    d = {t: 'x', (1,): 'y', frozenset([1, 2]): 'z'}
    q, r = divmod(17, 5)
    return [d[(1, 'a', (2, 3))], d[(1,)], d[frozenset([2, 1])], t[1:], t + (4,), t * 2, len(t), t.count(1),
            t.index('a'), (1, 2) < (1, 3), (1, 2) == (1, 2), (1, 2) != (1, 2), sorted([(2, 'b'), (1, 'z'), (1, 'a')]),
            str(t), str(()), str((1,)), f'{t}', '%s and %s' % ('x', (1, 2)), 'ab'.startswith(('x', 'a')),
            'a-b'.partition('-'), list(reversed((1, 2, 3))), isinstance(t, tuple), isinstance([], tuple),
            isinstance(1, (str, (float, int))), max((1, 2), (1, 3)), [q, r], list(zip('ab', (1, 2))),
            [k for k, v in {'a': 1}.items()], tuple('ab'), (), 3 in (1, 2, 3), json_dumps((1, [2, (3,)])),
            str({1, 2}), str(set()), str(frozenset()), str(frozenset(['a'])), {1, 2} == {2, 1}, {1} < {1, 2},
            {1, 2} >= {2}, {1} == frozenset([1]), sorted({3, 1} | {2}), sorted({3, 1} & {1}), sorted({3, 1} - {1}),
            sorted({3, 1} ^ {1, 5}), len({(1, 2), (1, 2)}), isinstance({1}, set), isinstance(frozenset(), frozenset)]
    '''
    r, _, _ = run(backend, body)
    assert r.ok, (r.error_type, r.error)
    t = (1, "a", (2, 3))
    want = ["x", "y", "z", t[1:], t + (4,), t * 2, 3, 1, 1, True, True, False, sorted([(2, "b"), (1, "z"), (1, "a")]),
            str(t), "()", "(1,)", f"{t}", "x and (1, 2)", True, "a-b".partition("-"), [3, 2, 1], True, False, True,
            (1, 3), [3, 2], [("a", 1), ("b", 2)], ["a"], ("a", "b"), (), True, json.dumps((1, [2, (3,)])),
            "{1, 2}", "set()", "frozenset()", "frozenset({'a'})", True, True, True, True, [1, 2, 3], [1], [3],
            [3, 5], 1, True, True]
    assert r.result == json.loads(json.dumps(want))


def test_int2_1_in_place_set_operators_keep_identity_and_frozensets_stay_immutable(backend):
    body = '''
    s = {1, 2}
    alias = s
    s |= {3}
    s -= {1}
    f = frozenset([1])
    g = f
    f |= frozenset([2])
    xs = [1]
    xs += (2, 3)
    xs += {4}
    return [sorted(alias), sorted(g), sorted(f), xs]
    '''
    r, _, _ = run(backend, body)
    assert r.ok and r.result == [[2, 3], [1], [1, 2], [1, 2, 3, 4]], (r.result, r.error)
    for bad in ("return (1,) + [2]", "return {1} | [2]", "return {1} + {2}", "return {} | [[1, 2]]",
                "return [1] + (2,)", "return {[1]}", "return {(1, [2]): 3}", "return frozenset([[1]])"):
        r, _, _ = run(backend, bad)
        assert not r.ok and r.error_type == "TypeError", (bad, r.error_type, r.error)


# =============================================================================================== INT2-2: defaults
@pytest.mark.parametrize("default,error_type", [
    ("1 // 0", "ZeroDivisionError"), ("[0] * 10 ** 9", "SizeExceeded"), ("call('delete_all')", "ActionRefused"),
    ("undefined_name", "NameError"), ("{}['k']", "KeyError"),
])
def test_int2_2_a_default_expression_of_the_entry_fails_the_run_like_any_skill_error(backend, default, error_type):
    r, env, _ = run(backend, f"def f(x={default}):\n    return 1\n", raw=True)
    assert not r.ok and r.error_type == error_type and env.log == [], (r.error_type, r.error)


def test_int2_2_loading_evaluates_nothing_a_component_never_called_does_nothing(backend):
    comp = "def comp(x=call('list_contacts'), y=1 // 0):\n    return 1\n"
    r, env, broker = run(backend, "return 7", sources={"comp": comp})
    assert r.ok and r.result == 7 and env.log == [] and broker.log == []
    r, env, _ = run(backend, "return comp()", sources={"comp": comp})          # called: its defaults are evaluated
    assert not r.ok and r.error_type == "ZeroDivisionError" and [a for a, _ in env.log] == ["list_contacts"]


def test_int2_2_defaults_are_evaluated_once_and_shared_between_calls(backend):
    comp = "def comp(acc=[], n=len('abc')):\n    acc.append(n)\n    return len(acc)\n"
    r, _, _ = run(backend, "return [comp(), comp(), comp([]), comp()]", sources={"comp": comp})
    assert r.ok and r.result == [1, 2, 1, 3]
    nested = "def g(x, acc=[]):\n    acc.append(x)\n    return acc\nreturn [g(1), g(2)]"
    r, _, _ = run(backend, nested)
    assert r.ok and r.result == [[1, 2], [1, 2]]


def test_int2_2_interpreter_load_does_not_evaluate_and_does_not_raise():
    it = _interp()
    seen = []
    it.handle = lambda a, k: seen.append(a) or {"ok": True, "obs": "{}"}
    it.load("f", "def f(x=call('a'), *, y=1 // 0):\n    return 1\n")
    assert seen == [] and it.globals["f"].defaults is None
    with pytest.raises(I.SkillRaise):
        it.run("f", {})
    assert seen == ["a"]


# =============================================================================================== INT2-3/4: cost models
def test_int2_3_every_dispatch_entry_has_a_cost_model():
    I._check_cost_models(Interpreter(lambda a, k: {})._all)
    builtins = {n for n, v in Interpreter(lambda a, k: {})._all.items() if type(v) is I.BuiltinFn}
    assert builtins == set(I.BUILTIN_COST)
    methods = {(t if t is not bool else int, n) for t, ns in I.METHODS.items() for n in ns}
    assert methods == set(I.METHOD_COST)
    assert set(I.OP_COST) >= set(I._BIN) | set(I._IBIN) | set(I._CMP) | set(I._UNARY)


def test_int2_3_a_dispatch_entry_without_a_cost_model_is_refused(monkeypatch):
    """The check that runs at import fails for a new method / builtin / operator that has no cost model."""
    builtins = Interpreter(lambda a, k: {})._all
    monkeypatch.setitem(I.METHODS, list, I.METHODS[list] | {"frob"})
    monkeypatch.setitem(I._METHOD_IMPL, (list, "frob"), lambda it, o: None)
    with pytest.raises(AssertionError, match="list.frob: no cost model"):
        I._check_cost_models(builtins)
    monkeypatch.undo()
    monkeypatch.delitem(I.METHOD_COST, (dict, "popitem"))
    with pytest.raises(AssertionError, match="dict.popitem: no cost model"):
        I._check_cost_models(builtins)
    monkeypatch.undo()
    monkeypatch.delitem(I.OP_COST, I.ast.BitOr)
    with pytest.raises(AssertionError, match="operator BitOr"):
        I._check_cost_models(builtins)
    monkeypatch.undo()
    monkeypatch.setitem(I.BUILTIN_COST, "abs", ("free", True))
    with pytest.raises(AssertionError, match="malformed cost model"):
        I._check_cost_models(builtins)
    monkeypatch.undo()
    monkeypatch.delitem(I.BUILTIN_COST, "abs")
    with pytest.raises(AssertionError, match="builtin 'abs' has no cost model"):
        Interpreter(lambda a, k: {})                                    # a builtin cannot even be constructed
    monkeypatch.undo()
    I._check_cost_models(builtins)


def test_int2_3_import_fails_when_a_builtin_is_added_without_a_cost_model(tmp_path):
    src = (SRC / "swm2" / "skills" / "interp.py").read_text()
    anchor = '("isinstance", b_isinstance, ()), ("call", b_call, ()),'
    assert src.count(anchor) == 1
    (tmp_path / "interp_mutant.py").write_text(src.replace(anchor, anchor + ' ("hex", lambda x: hex(x), ()),'))
    p = subprocess.run([sys.executable, "-c", "import interp_mutant"], capture_output=True, text=True,
                       cwd=str(tmp_path), timeout=60)
    assert p.returncode != 0 and "has no cost model" in p.stderr
    (tmp_path / "interp_ok.py").write_text(src)
    assert subprocess.run([sys.executable, "-c", "import interp_ok"], cwd=str(tmp_path), timeout=60).returncode == 0


# ---- one probe per dispatch entry: (how the operand is made from n, the operation on x, scaling of its work)
# "lin": the work grows with n and so must the fuel; "const": the fuel does not depend on n at all.
STR_ARGS = {"count": "'a'", "endswith": "'a'", "find": "'zz'", "index": "','", "partition": "'zz'",
            "removeprefix": "'ab'", "removesuffix": "','", "rfind": "'zz'", "rindex": "'a'", "rpartition": "'zz'",
            "startswith": "'zz'"}
BIG = "[(1 << 4000) + 7] * {n}"
LIST = "list(range({n}))"
BUILTIN_PROBES = {
    "str": (LIST, "return str(x)", "lin"), "int": ("['1' * 1200] * {n}", "return list(map(int, x))", "lin"),
    "float": ("['1.5'] * {n}", "return list(map(float, x))", "lin"), "bool": (LIST, "return bool(x)", "const"),
    "list": ("tuple(range({n}))", "return list(x)", "lin"), "tuple": (LIST, "return tuple(x)", "lin"),
    "set": (LIST, "return set(x)", "lin"), "frozenset": (LIST, "return frozenset(x)", "lin"),
    "dict": ("[[i, i] for i in range({n})]", "return dict(x)", "lin"), "len": (LIST, "return len(x)", "const"),
    "range": ("{n}", "return range(x)", "lin"), "enumerate": (LIST, "return list(enumerate(x))", "lin"),
    "zip": (LIST, "return list(zip(x, x))", "lin"), "map": (LIST, "return list(map(str, x))", "lin"),
    "filter": (LIST, "return list(filter(None, x))", "lin"), "reversed": (LIST, "return list(reversed(x))", "lin"),
    "iter": (LIST, "return list(iter(x))", "lin"), "next": (LIST, "return next(iter(x))", "const"),
    "sorted": (LIST, "return sorted(x)", "lin"), "min": (LIST, "return min(x)", "lin"),
    "max": (LIST, "return max(x)", "lin"), "sum": (LIST, "return sum(x)", "lin"),
    "any": ("[0] * {n}", "return any(x)", "lin"), "all": ("[1] * {n}", "return all(x)", "lin"),
    "abs": ("[-(1 << 4000)] * {n}", "return list(map(abs, x))", "lin"),
    "round": (BIG, "return [round(v, -1) for v in x]", "lin"),
    "divmod": (BIG, "return list(map(divmod, x, x[:1] * len(x)))", "lin"),
    "chr": ("list(range(256, 256 + {n}))", "return list(map(chr, x))", "lin"),
    "ord": ("'a' * {n}", "return ord(x[0])", "const"),
    "isinstance": ("(str,) * {n}", "return isinstance(1, x)", "lin"),
    "call": ("'q' * {n}", "return call('a', q=x)", "lin"), "require": (LIST, "return require(x)", "const"),
    "check": (LIST, "return check(x)", "const"),
    "json_loads": ("json_dumps(list(range({n})))", "return json_loads(x)", "lin"),
    "json_dumps": (LIST, "return json_dumps(x)", "lin"),
}
STR = "'ab ,' * {n}"
DICT = "{{i: i for i in range({n})}}"
SET = "set(range({n}))"
FSET = "frozenset(range({n}))"
METHOD_PROBES = {(str, n): (STR, f"return x.{n}({STR_ARGS.get(n, '')})", "lin") for n in I._STR_SIMPLE}
METHOD_PROBES.update({
    (str, "center"): (STR, "return x.center(len(x) * 2)", "lin"), (str, "ljust"): (STR, "return x.ljust(len(x) * 2)", "lin"),
    (str, "rjust"): (STR, "return x.rjust(len(x) * 2)", "lin"), (str, "zfill"): (STR, "return x.zfill(len(x) * 2)", "lin"),
    (str, "replace"): (STR, "return x.replace('a', 'bb')", "lin"),
    (str, "join"): ("['ab'] * {n}", "return ','.join(x)", "lin"),
    (list, "append"): (LIST, "x.append(1)\nreturn x", "const"),
    (list, "extend"): (LIST, "y = [1]\ny.extend(x)\nreturn y", "lin"),
    (list, "insert"): (LIST, "x.insert(0, 1)\nreturn x", "lin"), (list, "pop"): (LIST, "return x.pop(0)", "lin"),
    (list, "remove"): (LIST, "x.remove(x[-1])\nreturn x", "lin"), (list, "index"): (LIST, "return x.index(x[-1])", "lin"),
    (list, "count"): (LIST, "return x.count(-1)", "lin"), (list, "sort"): (LIST, "x.sort()\nreturn x", "lin"),
    (list, "reverse"): (LIST, "x.reverse()\nreturn x", "lin"), (list, "copy"): (LIST, "return x.copy()", "lin"),
    (list, "clear"): (LIST, "x.clear()\nreturn x", "lin"),
    (dict, "get"): (DICT, "return x.get(-1)", "const"), (dict, "keys"): (DICT, "return x.keys()", "lin"),
    (dict, "values"): (DICT, "return x.values()", "lin"), (dict, "items"): (DICT, "return x.items()", "lin"),
    (dict, "pop"): (DICT, "return x.pop(0, None)", "const"), (dict, "popitem"): (DICT, "return x.popitem()", "const"),
    (dict, "setdefault"): (DICT, "return x.setdefault(-1, 0)", "const"),
    (dict, "update"): (DICT, "y = {{}}\ny.update(x)\nreturn y", "lin"), (dict, "copy"): (DICT, "return x.copy()", "lin"),
    (dict, "clear"): (DICT, "x.clear()\nreturn x", "lin"),
    (I.ISet, "add"): (SET, "x.add(-1)\nreturn x", "const"), (I.ISet, "remove"): (SET, "x.add(0)\nx.remove(0)\nreturn x", "const"),
    (I.ISet, "discard"): (SET, "x.discard(0)\nreturn x", "const"), (I.ISet, "pop"): (SET, "return x.pop()", "const"),
    (I.ISet, "clear"): (SET, "x.clear()\nreturn x", "lin"), (I.ISet, "copy"): (SET, "return x.copy()", "lin"),
    (I.ISet, "update"): (SET, "y = set()\ny.update(x)\nreturn y", "lin"),
    (I.IFrozen, "copy"): (FSET, "return x.copy()", "const"),
    (I.ITuple, "count"): ("tuple(range({n}))", "return x.count(-1)", "lin"),
    (I.ITuple, "index"): ("tuple(range({n}))", "return x.index(x[-1])", "lin"),
    (float, "is_integer"): ("1.5", "return x.is_integer()", "const"),
    (int, "bit_length"): ("1 << 4000", "return x.bit_length()", "const"),
})
for _t, _mk in ((I.ISet, SET), (I.IFrozen, FSET)):
    for _n, _arg in (("union", "[-1]"), ("intersection", "x"), ("difference", "[-1]"),
                     ("symmetric_difference", "[-1]"), ("issubset", "x"), ("issuperset", "x"), ("isdisjoint", "[-1]")):
        METHOD_PROBES[(_t, _n)] = (_mk, f"return x.{_n}({_arg})", "lin")
OP_PROBES = {
    "Add": (BIG, "return [v + 3 for v in x]"), "Sub": (BIG, "return [v - 3 for v in x]"),
    "Mult": (BIG, "return [v * 2 for v in x]"), "Div": ("[12345] * {n}", "return [v / 7 for v in x]"),
    "FloorDiv": (BIG, "return [v // 3 for v in x]"), "Mod": ("[1 << 4000] * {n}", "return [(v + 5) % (v + 3) for v in x]"),
    "Pow": ("[(1 << 1000) + 1] * {n}", "return [v ** 3 for v in x]"), "LShift": ("[1 << 3000] * {n}", "return [v << 9 for v in x]"),
    "RShift": (BIG, "return [v >> 2 for v in x]"), "BitOr": (BIG, "return [v | 8 for v in x]"),
    "BitAnd": (BIG, "return [v & (v - 8) for v in x]"), "BitXor": (BIG, "return [v ^ 8 for v in x]"),
    "USub": (BIG, "return [-v for v in x]"), "Invert": (BIG, "return [~v for v in x]"), "UAdd": (BIG, "return [+v for v in x]"),
    "list_concat": (LIST, "return x + x"), "list_repeat": (LIST, "return x * 3"), "str_concat": (STR, "return x + x"),
    "str_repeat": (STR, "return x * 3"), "tuple_concat": ("tuple(range({n}))", "return x + x"),
    "str_percent": (STR, "return '%s|%s' % (x, x)"), "fstring": (STR, "return f'{{x}}{{x!r}}'"),
    "slice_list": (LIST, "return x[1:]"), "slice_str": (STR, "return x[1:]"), "slice_tuple": ("tuple(range({n}))", "return x[1:]"),
    "set_or": (SET, "return x | {{-1}}"), "set_and": (SET, "return x & x"), "set_sub": (SET, "return x - {{-1}}"),
    "set_xor": (SET, "return x ^ {{-1}}"), "dict_or": (DICT, "return x | {{-1: 0}}"),
    "list_comp": (LIST, "return [[v] for v in x]"), "dict_comp": (LIST, "return {{v: v for v in x}}"),
    "set_comp": (LIST, "return {{v for v in x}}"), "tuple_literal": (LIST, "return [(v, v) for v in x]"),
    "lambda": (LIST, "return [lambda: v for v in x]"), "star_args": (LIST, "return [*x]"),
    "unpack": (LIST, "a, *b = x\nreturn b"), "exception": (LIST, "return [ValueError(v, v) for v in x]"),
    "str_of_int": (BIG, "return [str(v) for v in x]"), "fstring_int": (BIG, "return [f'{{v}}' for v in x]"),
    "str_eq": (STR, "return [x == x[:-1] + '!', x < x[:-1] + '!']"), "list_in": (LIST, "return -1 in x"),
    "str_in": (STR, "return 'zz' in x"), "list_eq": (LIST, "return x == x[:]"), "del_item": (LIST, "del x[0]\nreturn 1"),
    "slice_assign": (LIST, "x[0:1] = [1, 2]\nreturn 1"),
}
PROBE_LIMITS = dict(max_collection=10 ** 7, max_str=10 ** 8, max_deep=10 ** 9, max_wire=10 ** 9)
PROBES = {**{f"builtin {k}": v for k, v in BUILTIN_PROBES.items()},
          **{f"method {t.__name__}.{n}": v for (t, n), v in METHOD_PROBES.items()},
          **{f"op {k}": (*v, "lin") for k, v in OP_PROBES.items()}}


GROWS_RECEIVER = {"method list.append", "method list.insert", "op slice_assign"}
SMALL_NUMBERS = {"op Div"}


def _probe(mk: str, op: str, n: int) -> tuple[int, int, int]:
    """(bytes charged, fuel charged, bytes really retained) by the operation alone, on an operand of size n."""
    it = _interp(**PROBE_LIMITS)
    it.handle = lambda a, k: {"ok": True, "obs": json.dumps(list(range(len(k.get("q", "")))))}
    it.load("mk", fn("return " + mk.format(n=n), name="mk"))
    it.load("op", fn(op.format(n=n), "x", name="op"))
    x = it._call_closure(it.globals["mk"], [], {})
    try:
        gc.collect()
        tracemalloc.start()
        m0 = tracemalloc.get_traced_memory()[0]
        a0, f0 = it.alloc_left, it.fuel
        r = it._call_closure(it.globals["op"], [x], {})
        charged, fuel = a0 - it.alloc_left, f0 - it.fuel
        gc.collect()
        retained = tracemalloc.get_traced_memory()[0] - m0
    except I.SkillRaise as e:
        raise AssertionError(f"probe failed: {e.value!r}") from None
    finally:
        tracemalloc.stop()
    del r, x
    return charged, fuel, retained


def test_int2_3_the_probes_cover_every_dispatch_entry():
    assert set(BUILTIN_PROBES) == set(I.BUILTIN_COST)
    assert set(METHOD_PROBES) == set(I.METHOD_COST)
    assert {k for k in OP_PROBES if hasattr(I.ast, k)} >= {t.__name__ for t in (*I._BIN, *I._UNARY)}


@pytest.mark.parametrize("label", sorted(PROBES))
def test_int2_3_every_dispatch_entry_charges_the_memory_it_keeps_and_the_work_it_does(label):
    """For EVERY builtin, method and operator: (1) the bytes charged to the allocation budget cover what the
    operation really keeps alive (measured with tracemalloc; half of it at least, 4 KB of slack); (2) fuel is
    proportional to the work: an 8 times larger operand costs more fuel for an operation that scans / copies it,
    and exactly the same for one declared constant. Counts only: no clock."""
    mk, op, scaling = PROBES[label]
    n = 4000
    charged, fuel, retained = _probe(mk, op, n)
    if label in GROWS_RECEIVER:
        # the host list re-allocates its whole slot array when it grows (tracemalloc sees a new block): what is
        # charged is the amortised cost, 8 bytes per new slot
        assert charged >= 8, f"{label}: charged {charged} bytes"
    elif label in SMALL_NUMBERS:
        # small ints / floats made by an operator are the documented unaccounted term of the memory bound
        # (InterpLimits.max_alloc: "about 100 bytes per fuel unit"): each costs at least one fuel unit
        assert charged + 100 * fuel >= 0.5 * retained - 4096, f"{label}: {charged} bytes + {fuel} fuel, {retained}"
    else:
        assert charged >= 0.5 * retained - 4096, f"{label}: charged {charged} bytes, really keeps {retained}"
    _, fuel8, _ = _probe(mk, op, 8 * n)
    if scaling == "const":
        assert fuel8 == fuel, f"{label}: declared constant, but fuel went {fuel} -> {fuel8}"
    else:
        assert fuel8 - fuel >= 7 * n / 8192, f"{label}: 8x the operand, fuel only {fuel} -> {fuel8}"


@pytest.mark.parametrize("label", sorted(k for k, v in PROBES.items() if v[2] == "const"))
def test_int2_4_operations_declared_constant_do_not_slow_down_with_the_operand(label):
    """The entries whose cost model is O(1) really are: 300 calls on an operand 16 times larger do not take
    several times longer (best of 5; a linear operation would take 16 times longer)."""
    mk, op, _ = PROBES[label]
    body = op.replace("return ", "r = ") if "\n" not in op else op.rsplit("\n", 1)[0]
    if label in ("builtin require", "builtin check"):
        body = op.replace("return ", "")

    def best(n: int) -> float:
        it = _interp(**PROBE_LIMITS)
        it.load("mk", fn("return " + mk.format(n=n), name="mk"))
        it.load("op", fn("i = 0\nwhile i < 300:\n    i += 1\n" + textwrap.indent(body.format(n=n), "    ")
                         + "\nreturn 1", "x", name="op"))
        times = []
        for _ in range(5):
            x = it._call_closure(it.globals["mk"], [], {})
            t0 = time.perf_counter()
            it._call_closure(it.globals["op"], [x], {})
            times.append(time.perf_counter() - t0)
        return min(times)
    small, large = best(4000), best(64000)
    assert large < 5 * small + 0.002, f"{label}: {small * 1e3:.2f} ms -> {large * 1e3:.2f} ms for a 16x operand"


@pytest.mark.parametrize("label,body", [
    ("abs", "x = -(1 << 4095)\nxs = [x] * 100000\nkeep = []\nwhile True:\n    keep.append(list(map(abs, xs)))"),
    ("divmod", "x = 1 << 4095\nxs = [x] * 100000\nkeep = []\nwhile True:\n    keep.append(list(map(divmod, xs, xs)))"),
    ("str_of_int", "x = 1 << 4095\nxs = [x] * 100000\nkeep = []\nwhile True:\n    keep.append(list(map(str, xs)))"),
    ("float", "xs = ['1.5'] * 100000\nkeep = []\nwhile True:\n    keep.append(list(map(float, xs)))"),
    ("chr", "xs = list(range(1000, 101000))\nkeep = []\nwhile True:\n    keep.append(list(map(chr, xs)))"),
    ("popitem_pairs", "keep = []\nwhile True:\n    keep.append({1: 2}.popitem())"),
    ("enumerate_pairs", "xs = [0] * 100000\nkeep = []\nwhile True:\n    keep.append(list(enumerate(xs)))"),
    ("exceptions", "keep = []\nwhile True:\n    keep.append(ValueError('a', 'b', 'c'))"),
    ("closures", "keep = []\nwhile True:\n    keep.append(lambda: 1)"),
    ("one_char_strings", "s = chr(1000) * 100000\nkeep = []\nwhile True:\n    keep.append(list(s))"),
])
def test_int2_3_allocation_bombs_end_at_the_allocation_budget_not_at_the_fuel(label, body):
    """The instances the auditor measured (abs / divmod / str of an int) and their neighbours, with fuel to spare:
    the BYTE budget stops them (deterministic: SizeExceeded, whatever the host speed)."""
    out = local(body, InterpLimits(fuel=10 ** 12, wall_s=FAR, max_alloc=8_000_000))
    assert out["error_type"] == "SizeExceeded", (label, out["error_type"], out["error"])


def test_int2_3_mutants_the_auditor_listed_are_killed():
    """M06 (_admit does not charge), M17 (closures not charged), M07 (keys that are frozensets skip the size
    check): each mechanism measured on its own."""
    it = _interp()
    a0 = it.alloc_left
    it._admit({"k": ["x" * 1000] * 50, "n": [1.5] * 100})
    assert a0 - it.alloc_left >= 50 * 8 + 1000 + 100 * 24                # M06: an admitted value is charged
    out = local("return len(x)", InterpLimits(max_alloc=50_000, wall_s=FAR), args={"x": "a" * 100_000}, params="x")
    assert out["error_type"] == "SizeExceeded"                           # ... the arguments of a run
    out = local("return len(call('a'))", InterpLimits(max_alloc=50_000, wall_s=FAR),
                handle=lambda a, k: {"ok": True, "obs": "b" * 100_000})
    assert out["error_type"] == "SizeExceeded"                           # ... an observation
    out = local("return len(json_loads(x))", InterpLimits(max_alloc=250_000, wall_s=FAR),
                args={"x": json.dumps(list(range(20000)))}, params="x")
    assert out["error_type"] == "SizeExceeded"                           # ... json_loads
    it = _interp()
    it.load("f", "def f():\n    return [lambda: 1, lambda: 2]\n")
    a0 = it.alloc_left
    it.run("f", {})
    assert a0 - it.alloc_left >= 2 * 200                                 # M17: every closure is charged
    out = local("keep = []\nfor i in range(100000):\n    keep.append(lambda: i)\nreturn 1",
                InterpLimits(max_alloc=1_000_000, wall_s=FAR, fuel=10 ** 9))
    assert out["error_type"] == "SizeExceeded"
    big = "t = tuple(range(100000))\nfs = frozenset([(t, 0), (t, 1), (t, 2), (t, 3), (t, 4), (t, 5), (t, 6), (t, 7)])\n"
    out = local(big + "fs = frozenset([(fs, 0), (fs, 1)])\nreturn len({fs: 1})", InterpLimits(wall_s=FAR))
    assert out["error_type"] == "SizeExceeded", out                      # M07: a frozenset key carries its units
    out = local(big + "fs = frozenset([(fs, 0), (fs, 1)])\nreturn fs in {1}", InterpLimits(wall_s=FAR))
    assert out["error_type"] == "SizeExceeded", out
    out = local("f = frozenset()\nfor i in range(70):\n    f = frozenset([f])\nreturn 1", InterpLimits(wall_s=FAR))
    assert out["error_type"] == "DepthExceeded"                          # ... and its depth
    out = local(big + "d = {fs: 1}\nn = 0\nwhile True:\n    n += 1\n    d.get(fs)\n",
                InterpLimits(wall_s=FAR, fuel=30_000))
    assert out["error_type"] == "FuelExhausted" and out["fuel_used"] == 30_000


# ---- fuel is a deterministic bound on work: every loop below ends in FuelExhausted with the wall clock an hour
# away, after exactly the fuel it was given
FUEL_LOOPS = {
    "pass": "while True:\n    pass",
    "key_measure_and_hash": "t = tuple(range(100000))\nbig = (t, t, t, t)\nd = {}\nwhile True:\n    d.get(big)",
    "int_in_long_list": "xs = list(range(100000))\nwhile True:\n    -1 in xs",
    "isinstance_of_long_spec": "spec = (str,) * 100000\nwhile True:\n    isinstance(1, spec)",
    "str_equality": "a = 'x' * 999999\nb = a[:-1] + 'y'\nwhile True:\n    a == b",
    "str_less_than": "a = 'x' * 999999\nb = a[:-1] + 'y'\nwhile True:\n    a < b",
    "list_reverse": "xs = list(range(100000))\nwhile True:\n    xs.reverse()",
    "list_pop_front": "xs = list(range(100000))\nwhile True:\n    xs.insert(0, xs.pop(0))",
    "list_count": "xs = list(range(100000))\nwhile True:\n    xs.count(-1)",
    "list_index_short_str": "xs = ['a'] * 99999 + ['b']\nwhile True:\n    xs.index('b')",
    "tuple_count": "xs = tuple(range(100000))\nwhile True:\n    xs.count(-1)",
    "sum": "xs = list(range(100000))\nwhile True:\n    sum(xs)",
    "min": "xs = list(range(100000))\nwhile True:\n    min(xs)",
    "str_find_short": "s = 'ab' * 400\nwhile True:\n    s.find('zz')",
    "str_in_short": "s = 'ab' * 400\nwhile True:\n    'zz' in s",
    "str_upper_short": "s = 'ab' * 400\nwhile True:\n    s.isalpha()",
    "int_parse": "s = '9' * 1200\nwhile True:\n    int(s)",
    "bigint_compare_list": "x = 1 << 4000\nxs = [x + 1] * 100000\nwhile True:\n    x in xs",
    "set_isdisjoint": "s = set(range(100000))\nt = list(range(100000, 100100))\nwhile True:\n    s.isdisjoint(t)",
    "dict_keys": "d = {i: i for i in range(50000)}\nwhile True:\n    d.keys()",
    "measure_compare": "a = [[i] for i in range(20000)]\nb = [[i] for i in range(20000)]\nwhile True:\n    a == b",
    "repr_nested": "a = [[i] for i in range(20000)]\nwhile True:\n    str(a)",
    "del_front": "xs = list(range(100000))\nwhile True:\n    del xs[0]\n    xs.append(1)",
    "tuple_build": "xs = list(range(1000))\nwhile True:\n    tuple(xs)",
    "swallowing": "while True:\n    try:\n        x = 1 // 0\n    except Exception:\n        pass",
}


@pytest.mark.parametrize("label", sorted(FUEL_LOOPS))
def test_int2_4_fuel_alone_ends_every_loop_of_host_operations(label):
    fuel = 150_000
    t0 = time.process_time()
    out = local(FUEL_LOOPS[label], InterpLimits(fuel=fuel, wall_s=FAR, max_alloc=10 ** 12))
    cpu = time.process_time() - t0
    assert out["error_type"] == "FuelExhausted" and out["fuel_used"] == fuel, (label, out["error_type"], out["error"])
    # not a limit, a sanity bound on what one fuel unit may cost: 150,000 units are about 0.1 s of plain evaluation
    assert cpu < 20, f"{label}: {cpu:.1f} s of CPU for {fuel} fuel units"


def test_int2_4_the_fuel_used_by_a_program_is_the_same_on_every_run_and_backend():
    body = ("xs = [i * 3 % 7 for i in range(5000)]\nd = {str(i): (i, i) for i in xs}\ns = sorted(xs)\n"
            "return [sum(xs), len(d), s[0], ','.join(map(str, xs))[:10], xs.count(3), (1, 2) in d.values()]")
    used = {run_interp({"f": fn(body)}, "f", {}, lambda a, k: {})["fuel_used"] for _ in range(5)}
    assert len(used) == 1 and 20_000 < used.pop() < 200_000
    code = ("import json\nfrom swm2.skills.interp import run_interp\n"
            f"print(json.dumps(run_interp({{'f': {fn(body)!r}}}, 'f', {{}}, lambda a, k: {{}})))")
    outs = {_subprocess(code, env={"PYTHONHASHSEED": str(seed)}).stdout.strip() for seed in (0, 1, 2)}
    assert len(outs) == 1 and json.loads(outs.pop())["ok"]


def test_int2_4_small_host_operations_accumulate_work():
    """4095 units were free before (rounded away); now a loop of small operations pays for all of them."""
    it = _interp()
    f0 = it.fuel
    for _ in range(1000):
        it._work(1000)
    assert f0 - it.fuel == 1000 * 1000 // I.HOST_BYTES_PER_FUEL
    a0 = it.alloc_left
    f0 = it.fuel
    for _ in range(100):
        it._alloc(4096)
    assert a0 - it.alloc_left == 409_600 and f0 - it.fuel == 100         # bytes written are work too


# =============================================================================================== INT2-5a: set order
SET_BODY = ("s = {'alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta', 'theta'}\ns.add('iota')\n"
            "s.discard('beta')\nf = frozenset(['x', 'y', 'z', 'alpha'])\nu = s | f\n"
            "return [list(s), list(f), list(u), list(s & f), list(u - s), list(s ^ f), s.pop(), list(set('hello')), "
            "[k for k in {w: 1 for w in s}], list(s.union(['q', 'r'])), list(s.intersection(f)), str(f)]")
SET_WANT = [["alpha", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota"], ["x", "y", "z", "alpha"],
            ["alpha", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "x", "y", "z"], ["alpha"],
            ["x", "y", "z"], ["gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "x", "y", "z"], "iota",
            ["h", "e", "l", "o"], ["alpha", "gamma", "delta", "epsilon", "zeta", "eta", "theta"],
            ["alpha", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "q", "r"], ["alpha"],
            "frozenset({'x', 'y', 'z', 'alpha'})"]


def test_int2_5a_set_iteration_order_is_insertion_order_in_five_separate_processes():
    """The same skill in 5 separate interpreter processes with 5 different hash seeds (backend interp), and 5
    interp-proc children (their own random seeds): one result, the documented one (insertion order; pop() takes
    the element added last)."""
    code = ("import json\nfrom swm2.sandbox.skills import Broker\nfrom swm2.skills.sandbox_exec import run_sandboxed\n"
            f"r = run_sandboxed({{'f': {fn(SET_BODY)!r}}}, 'f', {{}}, Broker(lambda a, k: (True, ''), ()), "
            "backend='interp')\nprint(json.dumps([r.ok, r.result]))")
    outs = [json.loads(_subprocess(code, env={"PYTHONHASHSEED": str(seed)}).stdout.strip().splitlines()[-1])
            for seed in (1, 2, 3, 4, 5)]
    assert all(o == [True, SET_WANT] for o in outs), outs[0]
    if PROC_OK:
        for _ in range(5):
            r, _, _ = run("interp-proc", SET_BODY)
            assert r.ok and r.result == SET_WANT


def test_int2_5a_set_semantics_match_cpython_sets():
    import random
    rnd = random.Random(7)
    for _ in range(40):
        a = [rnd.randrange(12) for _ in range(rnd.randrange(9))]
        b = [rnd.randrange(12) for _ in range(rnd.randrange(9))]
        body = (f"a = set({a})\nb = frozenset({b})\nc = set(a)\nc.update(b)\nd = set(a)\nd.discard(3)\n"
                "return [sorted(a | b), sorted(a & b), sorted(a - b), sorted(a ^ b), a == b, a <= b, a < b, a >= b, "
                "a > b, a != b, a.isdisjoint(b), a.issubset(b), a.issuperset(b), sorted(a.union(b, [99])), "
                "sorted(a.intersection(b)), sorted(a.difference(b)), sorted(a.symmetric_difference(b)), len(a), "
                "sorted(c), sorted(d), 3 in a, 3 not in b, sorted(b | a), sorted(b - a), bool(a), "
                "len({frozenset(a), frozenset(sorted(a)), frozenset(reversed(sorted(a)))})]")
        out = local(body)
        A, B = set(a), frozenset(b)
        want = [sorted(A | B), sorted(A & B), sorted(A - B), sorted(A ^ B), A == B, A <= B, A < B, A >= B, A > B,
                A != B, A.isdisjoint(B), A.issubset(B), A.issuperset(B), sorted(A.union(B, [99])),
                sorted(A.intersection(B)), sorted(A.difference(B)), sorted(A.symmetric_difference(B)), len(A),
                sorted(A | B), sorted(A - {3}), 3 in A, 3 not in B, sorted(B | A), sorted(B - A), bool(A), 1]
        assert out["ok"] and out["result"] == want, (a, b, out)


# =============================================================================================== INT2-5b: CPU time
def test_int2_5b_cpu_time_limit_is_the_same_failed_run_under_both_backends(backend):
    body = "n = 0\nwhile True:\n    n += 1"
    r, _, _ = run(backend, body, limits=SkillLimits(wall_s=120, cpu_s=1, fuel=10 ** 12))
    assert not r.ok and r.error_type == "DeadlineExceeded" and "CPU-time limit" in r.error and r.timed_out, \
        (r.error_type, r.error)


def test_int2_5b_time_spent_in_the_environment_is_not_the_skills_cpu_time():
    def execute(action, args):
        t0 = time.process_time()
        while time.process_time() - t0 < 0.6:
            pass
        return True, "{}"
    r, _, _ = run("interp", "call('list_contacts')\ncall('list_contacts')\nreturn 1", execute=execute,
                  limits=SkillLimits(wall_s=120, cpu_s=1))
    assert r.ok and r.result == 1, (r.error_type, r.error)


# =============================================================================================== INT2-6: strict JSON
@pytest.mark.parametrize("expr", ["float('nan')", "float('inf')", "-float('inf')", "json_loads('NaN')",
                                  "[1, {'k': json_loads('[Infinity]')}]"])
def test_int2_6a_non_finite_numbers_never_reach_the_environment(backend, expr):
    seen = []

    def execute(action, args):
        seen.append(args)
        return True, "{}"
    r, _, broker = run(backend, f"x = {expr}\ntry:\n    call('list_contacts', q=x)\nexcept TypeError:\n"
                                "    return 'refused'\nreturn 'sent'", execute=execute)
    assert seen == [] and broker.log == [] and r.ok and r.result == "refused", (seen, r.result, r.error)


@pytest.mark.parametrize("expr", ["'x' + chr(55296)", "[chr(0xDFFF)]", "{'k' + chr(0xD800): 1}",
                                  "json_loads('\"\\\\udc00\"')"])
def test_int2_6b_lone_surrogates_do_not_leave_the_interpreter(backend, expr):
    seen = []

    def execute(action, args):
        seen.append(args)
        return True, "{}"
    r, _, _ = run(backend, f"return {expr}")
    assert not r.ok and r.error_type == "NonPlainResult" and "surrogate" in r.error, (r.ok, r.error_type, r.error)
    r, _, _ = run(backend, f"call('list_contacts', q={expr})\nreturn 1", execute=execute)
    assert not r.ok and r.error_type == "TypeError" and seen == []
    for body in (f"raise ValueError({expr})", f"check(False, str({expr}))"):
        r, _, _ = run(backend, body)
        assert not r.ok
        json.dumps([r.error, r.violations], ensure_ascii=False).encode("utf-8")      # encodable
    r, _, _ = run(backend, "return ['\\U0001F600', chr(0x1F600), 'é', '\\\\ud800 as text']")
    assert r.ok and r.result == ["\U0001F600", "\U0001F600", "é", "\\ud800 as text"]  # real text is untouched


# =============================================================================================== INT2-7: broker log
class _Truthless:
    def __bool__(self):
        raise ValueError("ambiguous")


def test_int2_7_the_action_is_logged_before_the_environment_runs():
    seen = {}

    def execute(action, args):
        seen["log"] = [dict(e) for e in broker.log]
        return True, "sent"
    broker = EffectBroker(execute, ["send_email"], key_fn=lambda a, k: a, is_write=lambda a, k: True)
    assert broker.handle("send_email", {"to": "a@b.c"}) == {"ok": True, "obs": "sent"}
    assert [e["verdict"] for e in seen["log"]] == ["executed"]          # already there while it executes
    assert broker.log[0]["ok"] is True and broker.log[0]["obs"] == "sent" and broker.log[0]["write"] is True


def test_int2_7_an_interrupted_or_unusable_execution_is_still_in_the_log():
    def interrupted(action, args):
        raise KeyboardInterrupt()
    broker = EffectBroker(interrupted, ["send_email"], key_fn=lambda a, k: a, is_write=lambda a, k: True)
    with pytest.raises(KeyboardInterrupt):
        broker.handle("send_email", {"to": "a@b.c"})
    assert broker.executed == 1 and broker.log[0]["verdict"] == "executed" and not broker.log[0]["ok"]
    assert "KeyboardInterrupt" in broker.log[0]["obs"]
    broker = EffectBroker(lambda a, k: (_Truthless(), "sent"), ["send_email"], key_fn=lambda a, k: a,
                          is_write=lambda a, k: True)
    reply = broker.handle("send_email", {"to": "a@b.c"})
    assert "refused" in reply and "was executed" in reply["refused"]    # the run stops; the write is on record
    assert broker.executed == 1 and broker.log[0]["verdict"] == "executed" and broker.log[0]["ok"] is False


def test_int2_7_the_observation_filter_sees_the_log_without_the_current_action():
    seen = []

    def obs_filter(action, args, ok, obs, earlier):
        seen.append(len(earlier))
        return obs
    broker = EffectBroker(lambda a, k: (True, "x"), ["a"], key_fn=lambda a, k: a, is_write=lambda a, k: False,
                          obs_filter=obs_filter)
    broker.handle("a", {})
    broker.handle("a", {})
    assert seen == [0, 1]


# =============================================================================================== INT2-8: static gate
def test_int2_8_the_syntax_tree_is_bounded_at_parse():
    chain = "def f() -> int:\n    return " + "+".join(["1"] * 10_000) + "\n"
    rep = static_gate(chain, "f", ToyAdapter(), backend="interp")
    assert not rep.passed and any(c.name == "dialect" and not c.ok for c in rep.checks)
    deep = "def f() -> int:\n    return " + "+".join(["1"] * (I.MAX_AST_DEPTH + 50)) + "\n"
    rep = static_gate(deep, "f", ToyAdapter(), backend="interp")
    assert not rep.passed and "nested deeper" in " ".join(c.detail for c in rep.checks if not c.ok)
    assert any("nested deeper" in p for p in check_source(deep, "f"))
    assert local("return " + "+".join(["1"] * (I.MAX_AST_DEPTH + 50)))["error_type"] == "SkillValidationError"
    fine = "def f() -> int:\n    return " + "+".join(["1"] * 100) + "\n"
    assert not check_source(fine, "f") and local("return " + "+".join(["1"] * 100))["result"] == 100
    wide = "def f():\n    return [" + ", ".join(["0"] * (I.MAX_AST_NODES + 10)) + "]\n"
    assert any("syntax nodes" in p for p in check_source(wide, "f"))
    many = "def f():\n" + "".join(f"    x{i} = {i}\n" for i in range(3000)) + "    return x2999\n"
    assert not check_source(many, "f") and local(many.split("\n", 1)[1].replace("    ", ""))["result"] == 2999


def test_int2_8_the_static_gate_never_raises_on_hostile_sources():
    for src in ("def f():\n    return " + "(" * 500 + "1" + ")" * 500 + "\n",
                "def f():\n    return " + "[" * 300 + "]" * 300 + "\n",
                "def f():\n" + "".join("    " * (i + 1) + "if 1:\n" for i in range(90)) + "    " * 91 + "return 1\n",
                "def f():\n    return " + "-" * 5000 + "1\n", "def f(:\n", "", "\x00", "def f():\n    return 1\n" * 2):
        rep = static_gate(src, "f", ToyAdapter(), backend="interp")
        assert isinstance(rep.passed, bool)


# =============================================================================================== the memory watchdog
def test_watchdog_kill_threshold_leaves_headroom_under_the_limit():
    assert SE.RSS_HEADROOM_MB >= 64 + 8                                  # the interpreter's whole byte budget + 8 MB
    assert SE._rss_kill_above(512) == 512 - SE.RSS_HEADROOM_MB == 440
    assert SE._rss_kill_above(4) == 3 and SE._rss_kill_above(64) == 48
    assert SE.RSS_POLL_S <= 0.01
    assert SE._interp_limits(SkillLimits(max_alloc=10 ** 12)).max_alloc == 64_000_000


@pytest.mark.skipif(not PROC_OK, reason="interp-proc unavailable here")
def test_watchdog_fails_closed_when_the_resident_size_cannot_be_read(monkeypatch):
    monkeypatch.setattr(SE, "_child_rss_mb", lambda pid: 0.0)
    t0 = time.time()
    r, env, _ = run("interp-proc", "n = 0\nwhile n < 10 ** 9:\n    n += 1\nreturn call('list_contacts')",
                    limits=SkillLimits(wall_s=30, cpu_s=30, fuel=10 ** 12))
    assert not r.ok and r.error_type == "MemoryWatchdogUnavailable" and r.exit_code == -9 and env.log == []
    assert time.time() - t0 < 10 and "memory watchdog cannot read the child's resident size" in r.violations


@pytest.mark.skipif(not PROC_OK, reason="interp-proc unavailable here")
def test_watchdog_a_child_that_exits_normally_is_not_failed_by_the_unreadable_check():
    for _ in range(5):
        r, _, _ = run("interp-proc", "return 1")
        assert r.ok and r.result == 1


_FAST_CHILD = "import time\nkeep = []\nwhile True:\n    keep.append(b'x' * (8 << 20))\n    time.sleep(0.005)\n"


@pytest.mark.skipif(not (sys.platform == "darwin" or sys.platform.startswith("linux")), reason="no RSS probe here")
def test_watchdog_overshoot_is_bounded_for_a_child_without_any_budget():
    """The watchdog itself, on a child that is NOT the interpreter (no byte budget, no rlimit): it touches 8 MB
    every 5 ms (about 1.2 GB/s) and never reports. Limit 300 MB: killed at 300 - 72 = 228 MB resident, and its
    peak stays under the limit (one poll of growth is 12 MB against 72 MB of headroom)."""
    code = textwrap.dedent(f'''
        import json, resource, subprocess, sys
        import swm2.skills.sandbox_exec as SE
        from swm2.sandbox.skills import Broker, SkillLimits
        run = SE.SkillRun("f", {{}}, False)
        def start(w, r):
            return subprocess.Popen([sys.executable, "-I", "-c", {_FAST_CHILD!r}], stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, pass_fds=(w, r))
        SE._rpc(run, start, {{}}, Broker(lambda a, k: (True, ""), ()), SkillLimits(wall_s=30), grace_s=2.0,
                timeout_code=None, rss_limit_mb=300)
        scale = 1 if sys.platform == "darwin" else 1024
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale / 2 ** 20
        print(json.dumps({{"error_type": run.error_type, "error": run.error, "exit": run.exit_code, "peak_mb": peak}}))
    ''')
    p = _subprocess(code)
    assert p.returncode == 0, p.stderr[-500:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    print("WATCHDOG", out)
    assert out["error_type"] == "MemoryLimitExceeded" and out["exit"] == -9, out
    assert 228 <= out["peak_mb"] < 300, out


@pytest.mark.skipif(not (PROC_OK and sys.platform == "darwin"), reason="needs interp-proc on macOS (no memory rlimit)")
def test_watchdog_small_limit_overshoot_is_bounded_by_the_byte_budget():
    """Under a limit smaller than 4 headrooms the threshold is 3/4 of the limit (40 MB -> 30 MB) and what the
    interpreter child can still allocate after a poll is its byte budget: 1 MB strings as fast as it can, killed
    by the watchdog, peak under threshold + budget (64 MB) + baseline slack."""
    code = textwrap.dedent('''
        import json, resource
        from swm2.sandbox.skills import SkillLimits, Broker
        from swm2.skills.sandbox_exec import run_sandboxed
        src = "def f():\\n    keep = []\\n    while True:\\n        keep.append('a' * 999990 + str(len(keep)))\\n"
        r = run_sandboxed({"f": src}, "f", {}, Broker(lambda a, k: (True, ""), ()), backend="interp-proc",
                          limits=SkillLimits(wall_s=60, cpu_s=60, as_mb=40))
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2 ** 20
        print(json.dumps({"ok": r.ok, "error_type": r.error_type, "error": r.error, "peak_mb": peak}))
    ''')
    out = json.loads(_subprocess(code).stdout.strip().splitlines()[-1])
    print("WATCHDOG", out)
    assert not out["ok"] and out["error_type"] == "MemoryLimitExceeded", out
    assert out["peak_mb"] < 30 + 64 + 16, out
