"""The skill dialect interpreter (swm2.skills.interp): semantics.

1. Differential: a corpus of dialect programs (test-authored, pure) is run by the interpreter and by CPython; the
   JSON results must be equal. (CPython's ``exec`` is used HERE, on the test's own snippets, as the oracle; the
   interpreter itself never calls exec / eval / compile -- asserted on its source below.)
2. The helpers (``call`` / ``require`` / ``check`` / ``json_loads`` / ``json_dumps``), exceptions and composition
   behave as in ``_child.py``, through ``run_sandboxed(backend="interp")`` with the same EffectBroker.
3. Every recorded real LLM-written skill (archaeology/raw/P2_skills_impl/p2dev_skills_resynth_s0/llm_calls.jsonl)
   is inside the interpreter's whitelist or rejected with a precise reason; the coverage count is printed (-s).
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from swm2.sandbox.skills import SkillLimits
from swm2.skills import fakes
from swm2.skills.dialect import NAMESPACES, RUNTIME_NAMES, SWM2_BUILTINS, V1_RUNTIME_NAMES
from swm2.skills.interp import (ALL_METHODS, IMPLEMENTED_NAMES, InterpLimits, check_source, run_interp)
from swm2.skills.sandbox_exec import EffectBroker, run_sandboxed

from swm2_skills_toy import SEND_SKILL, ToyAdapter, ToyEnv

TRACK = Path(__file__).resolve().parents[3]
INTERP_SRC = TRACK / "src" / "swm2" / "skills" / "interp.py"
RECORDED = TRACK / "archaeology" / "raw" / "P2_skills_impl" / "p2dev_skills_resynth_s0" / "llm_calls.jsonl"


def test_the_interpreter_never_calls_exec_eval_or_compile():
    tree = ast.parse(INTERP_SRC.read_text())
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert not called & {"exec", "eval", "compile", "__import__", "globals", "locals", "vars", "setattr"}
    # getattr is used with a name from the method whitelist only (str / set methods on exact plain types)
    attr_calls = [n.func for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    assert not {f.attr for f in attr_calls} & {"exec", "eval", "literal_eval", "import_module", "format_map"}
    # the only "compile" is re.compile of the module's own two constant patterns
    assert all(isinstance(f.value, ast.Name) and f.value.id == "re" for f in attr_calls if f.attr == "compile")
    imports = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
              {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert imports <= {"__future__", "ast", "json", "operator", "re", "sys", "time", "dataclasses", "typing"}


def test_every_runtime_name_of_the_dialect_is_implemented():
    assert set(SWM2_BUILTINS) <= IMPLEMENTED_NAMES and set(RUNTIME_NAMES) <= IMPLEMENTED_NAMES
    assert set(V1_RUNTIME_NAMES) <= IMPLEMENTED_NAMES
    assert not ALL_METHODS & {"format", "format_map", "encode", "translate", "maketrans", "fromkeys"}
    assert not any(m.startswith("_") for m in ALL_METHODS)


# ----------------------------------------------------------------------------------------------- 1 differential
PROGRAMS = [
    # arithmetic, comparison chains, boolean values
    ("def f(a, b):\n    return [a + b, a - b, a * b, a / b, a // b, a % b, a ** 2, -a, +a, ~a, a << 2, a >> 1, "
     "a | b, a & b, a ^ b, divmod(a, b), abs(-a), round(a / b, 3), 1 < a <= 17 > b, a == b, a != b, "
     "a and b, 0 or b, not a, a if b else 0]\n", {"a": 17, "b": 5}),
    ("def f(x):\n    return [x * 1.5, x / 3, round(x * 1.005, 2), float('2.5') + int('7'), int(3.9), int('ff', 16), "
     "str(1.0), str(None), str(True), bool(''), bool([0]), 7 // 2, -7 // 2, -7 % 3, 2 ** -1, 10 ** 20]\n", {"x": 4}),
    # strings and their methods
    ("def f(s):\n    return [s.strip().lower(), s.upper(), s.split(), s.split(',', 1), s.strip().replace('a', 'A'), "
     "s.find('x'), s.find('zz'), s.startswith(' he'), s.endswith(('y', ' ')), ' - '.join(s.split()), "
     "s.strip().capitalize(), s.casefold(), s.rstrip(), s.lstrip(), s.isdigit(), '12'.isdigit(), 'ab'.isalpha(), "
     "'a1'.isalnum(), 'AB'.isupper(), s.splitlines(), s.count('l'), s[1:4], s[::-1], s[-3:], len(s), 'x' in s, "
     "s.strip().title(), s.partition(','), s.rpartition('l'), s.strip().zfill(20), s.strip().center(21, '*'), "
     "s.index('h'), s.rfind('l'), s.strip().swapcase(), s.removeprefix(' '), s * 2, s + '!', 'a,b'.rsplit(',')]\n",
     {"s": " hello, world x\ny "}),
    ("def f(n, name, pi, items):\n    return [f'{n}', f'{n:5d}|{n:<5}|{n:>5}|{n:^5}|{n:05d}', f'{pi:.2f} {pi:8.3f} "
     "{pi:e}', f'{name!r} {name!s} {name:>8} {name:*^9}', f'{items} {items!r}', f'{n:,} {1234567:,} {n:x} {n:b} "
     "{0.5:.0%}', f'{{literal}} {n + 1} {name.upper()}', f'{None} {True} {[1, (2, 3)]} {dict(a=1)}', "
     "'%s has %d items (%.1f%%) %r' % (name, n, pi, name), '%s' % n, '%5d|%-5d|%05.1f' % (n, n, pi)]\n",
     {"n": 42, "name": "ann", "pi": 3.14159, "items": ["a", 1, None]}),
    # lists, tuples, slices, unpacking
    ("def f(xs):\n    ys = list(xs)\n    ys.append(9)\n    ys.extend([7, 8])\n    ys.insert(0, -1)\n    p = ys.pop()\n"
     "    q = ys.pop(0)\n    ys.remove(3)\n    zs = sorted(ys, reverse=True)\n    ys.sort()\n    ws = ys.copy()\n"
     "    ws.reverse()\n    a, b, *rest = ws\n    (c, d), e = (1, 2), 3\n    ys[0] = 100\n    ys[1:3] = ['s']\n"
     "    del ws[0]\n    t = tuple(xs)\n    return [ys, zs, ws, p, q, a, b, rest, c, d, e, xs.index(4), xs.count(1), "
     "t.count(1), t.index(5), t[1:], t + (0,), [0] * 3, xs[::2], xs[-1], len(t), 3 in xs, 30 not in xs, "
     "min(xs), max(xs), sum(xs), min(xs, key=lambda v: -v), max([], default='none'), min(3, 1, 2)]\n",
     {"xs": [3, 1, 4, 1, 5, 9, 2, 6]}),
    # dicts and sets
    ("def f(d):\n    e = dict(d)\n    e['new'] = 1\n    e.update({'k': 'v'}, z=26)\n    got = e.pop('a')\n"
     "    miss = e.pop('nope', 'default')\n    e.setdefault('lst', []).append(1)\n    e.setdefault('lst', []).append(2)\n"
     "    del e['new']\n    s = set(d)\n    s.add('q')\n    s.discard('a')\n    s.discard('not there')\n"
     "    fs = frozenset(['a', 'b'])\n    merged = {**d, 'b': 20, **{'c': 30}}\n    counts = {}\n"
     "    for ch in 'abracadabra':\n        counts[ch] = counts.get(ch, 0) + 1\n"
     "    return [e, got, miss, sorted(s), sorted(fs | {'c'}), sorted(s & fs), sorted(s - fs), sorted(s ^ fs), "
     "'b' in s, sorted(d.keys()), sorted(d.values()), sorted(d.items()), list(d), len(d), d.get('zz'), "
     "d.get('zz', 0), 'a' in d, merged, counts, sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])), "
     "s.issuperset(['b']), fs.issubset(s), s.isdisjoint([1]), sorted(s.union(['u'], ['v'])), d | {'x': 1}, "
     "{k: v for k, v in d.items() if v > 1}, sorted({v % 2 for v in d.values()}), {(1, 2): 'tuple key'}[(1, 2)]]\n",
     {"d": {"a": 1, "b": 2, "c": 3}}),
    # control flow, comprehensions, iterators
    ("def f(n):\n    out = []\n    i = 0\n    while True:\n        i += 1\n        if i % 2:\n            continue\n"
     "        if i > n:\n            break\n        out.append(i)\n    else:\n        out.append('never')\n"
     "    for x in range(3):\n        pass\n    else:\n        out.append('for-else')\n"
     "    for x in range(10):\n        if x == 2:\n            break\n    else:\n        out.append('not reached')\n"
     "    grid = [[r * c for c in range(3)] for r in range(3)]\n"
     "    flat = [v for row in grid for v in row if v]\n"
     "    pairs = list(zip('abc', range(3), [True, False, None]))\n    en = list(enumerate('xy', 1))\n"
     "    it = iter([1, 2, 3])\n    first = next(it)\n    rest = list(it)\n    done = next(it, 'done')\n"
     "    gen = (v * v for v in range(5))\n    g0 = next(gen)\n    return [out, grid, flat, pairs, en, first, rest, "
     "done, g0, sum(gen), any(v > 3 for v in flat), all(flat), list(map(str, range(3))), "
     "list(map(lambda a, b: a + b, [1, 2], [10, 20])), list(filter(None, [0, 1, '', 'a'])), "
     "list(filter(lambda v: v % 2, range(6))), list(reversed([1, 2, 3])), ''.join(reversed('abc')), "
     "list(range(2, 11, 3)), list(range(5, 0, -2)), next((v for v in flat if v > 100), None), x, "
     "[chr(ord('a') + k) for k in range(3)], tuple(v for v in 'ab'), sorted('bca'), "
     "isinstance(n, int), isinstance('s', (int, str)), isinstance([], dict), isinstance(True, int), "
     "isinstance(1.0, float), isinstance(None, str), isinstance((1,), tuple), isinstance({1}, (set, frozenset))]\n",
     {"n": 9}),
    # functions: nested def, closures, defaults, keyword-only, *args / **kwargs, recursion, lambda
    ("def f(xs):\n    seen = []\n    def norm(v, lower=True, *, strip=True):\n        v = str(v)\n"
     "        if strip:\n            v = v.strip()\n        seen.append(v)\n        return v.lower() if lower else v\n"
     "    def fact(k):\n        return 1 if k <= 1 else k * fact(k - 1)\n"
     "    def collect(*a, **kw):\n        return [list(a), sorted(kw.items())]\n"
     "    def outer(k):\n        def inner(j):\n            return j + k\n        return inner\n"
     "    add5 = outer(5)\n    sq = lambda v, p=2: v ** p\n    args = [1, 2]\n    kw = {'b': 2}\n"
     "    return [[norm(x) for x in xs], norm(' Q ', False), norm(' Q ', lower=False, strip=False), seen, "
     "fact(10), collect(1, *args, a=1, **kw), add5(1), sq(3), sq(2, 10), sq(p=3, v=2)]\n", {"xs": [" A", "b ", 3]}),
    # exceptions
    ("def f(d):\n    log = []\n    try:\n        d['missing']\n    except KeyError as e:\n        log.append(['key', str(e)])\n"
     "    try:\n        [1][5]\n    except IndexError:\n        log.append('index')\n"
     "    try:\n        int('x')\n    except (TypeError, ValueError) as e:\n        log.append('value')\n"
     "    try:\n        1 / 0\n    except ZeroDivisionError as e:\n        log.append(str(e))\n"
     "    try:\n        None + 1\n    except TypeError:\n        log.append('type')\n"
     "    try:\n        raise ValueError('boom')\n    except Exception as e:\n        log.append(str(e))\n"
     "    else:\n        log.append('no')\n    finally:\n        log.append('finally')\n"
     "    try:\n        log.append('body')\n    except Exception:\n        log.append('no')\n    else:\n"
     "        log.append('else')\n    finally:\n        log.append('finally2')\n"
     "    def g():\n        try:\n            return 'returned'\n        finally:\n            log.append('cleanup')\n"
     "    log.append(g())\n"
     "    try:\n        try:\n            raise KeyError('inner')\n        except KeyError:\n            raise\n"
     "    except Exception as e:\n        log.append(['reraised', isinstance(e, KeyError), isinstance(e, ValueError)])\n"
     "    try:\n        next(iter([]))\n    except StopIteration:\n        log.append('stop')\n"
     "    try:\n        a, b = [1, 2, 3]\n    except ValueError:\n        log.append('unpack')\n"
     "    try:\n        assert d == {}, 'not empty'\n    except Exception as e:\n        log.append(str(e))\n"
     "    for i in range(3):\n        try:\n            if i == 1:\n                continue\n"
     "            if i == 2:\n                break\n        finally:\n            log.append(i)\n"
     "    return log\n", {"d": {"k": 1}}),
    # aliasing and mutation semantics
    ("def f():\n    a = [1, 2]\n    b = a\n    b.append(3)\n    c = a[:]\n    c.append(4)\n    d = {'l': a}\n"
     "    d['l'] += [5]\n    a += [6]\n    t = (a,)\n    n = 1\n    m = n\n    m += 1\n    s = 'x'\n    r = s\n"
     "    r += 'y'\n    x = y = []\n    x.append(1)\n    k = [0] * 2\n    k[0] += 5\n    k[-1] -= 1\n"
     "    return [a, b, c, d, t, n, m, s, r, y, a is b, a is not c, a == a[:], None is None, k]\n", {}),
]


# in-place operators on subscripts, sort keys, set / dict updates, popitem
PROGRAMS.append(('''def f():
    d = {'a': [1, 2, 3]}
    d['a'][0:2] += [9]
    d['n'] = 1
    d['n'] *= 5
    del d['a'][0]
    x = [3, 1, 2]
    x.sort(key=lambda v: -v)
    y = sorted(['bb', 'a', 'ccc'], key=len, reverse=True)
    s = {1, 2}
    s.update([3], (4,))
    s |= {9}
    e = dict([('k', 1)], z=2)
    e.update([('q', 3)])
    t = x.pop()
    return [d, x, y, sorted(s), e, t, list(e.items()), e.popitem(), [1, 2, 3].index(2), 'abc'.index('c')]
''', {}))
# unpacking, star expressions, argument binding, conversions, conditional expressions
PROGRAMS.append(('''def f():
    out = []
    for i, (a, b) in enumerate([(1, 2), (3, 4)]):
        out.append(i * a + b)
    m = [[1, 2], [3, 4]]
    m[1][0] = 'x'
    first, *mid, last = 'abcde'
    q = [*out, *m[0], *'ab']
    k = {**{'a': 1}, 'b': 2}
    def g(a, b=2, *args, c=3, **kw):
        return [a, b, list(args), c, sorted(kw)]
    return [out, m, first, mid, last, q, k, g(1), g(1, 5, 6, 7, c=8, z=9), (lambda *a: len(a))(1, 2, 3), max('abc'),
            min([2, 1], [1, 5]), sum([0.5, 1], 2), round(2.567, 1), round(7), abs(-2.5), divmod(-7, 2), int(True),
            float(3), str([1, 'a', None, 2.0, (1,)]), str({'a': {1, }}), 'x' if [] else 'y', 1 if 0 else 2 if 0 else 3]
''', {}))
# scoping: closures read the enclosing scope, late binding, default capture, mutation through a box, unbound local
PROGRAMS.append(('''def f():
    x = 10
    def inner():
        return x + 1
    def shadow():
        x = 5
        return x
    fs = [lambda i=i: i * 2 for i in range(3)]
    late = [lambda: j for j in range(3)]
    def counter():
        box = [0]
        def inc():
            box[0] += 1
            return box[0]
        return inc
    c = counter()
    c()
    try:
        def bad():
            y = y + 1
            return y
        bad()
        r = 'no error'
    except Exception as e:
        r = 'unbound'
    return [inner(), shadow(), x, [g() for g in fs], [g() for g in late], c(), c(), r]
''', {}))
# indexing, slicing, comparison and precedence
PROGRAMS.append(('''def f():
    s = 'Hello World'
    return [s[0], s[-1], s[2:5], s[:5], s[6:], s[::2], s[::-1], s[10:100], s[5:2], [1, 2, 3, 4][1:-1],
            (1, 2, 3)[::-1], 'a' < 'b', [1, 2] < [1, 3], (1, 'a') == (1, 'a'), 1 == 1.0, True == 1, None == 0,
            'a' * 0, [] + [], not [], bool({}), 3 in {3: 1}, 'ell' in s, 5 // 2 * 2 + 5 % 2, 2 ** 3 ** 2, -2 ** 2,
            (1, 2)[1], {'a': 1}['a'], f'{s:.5}', f'{3:03}', f'{1.5:>6.2f}', f'{True}', f'{s!r:>15}', f"{'nested'}"]
''', {}))


def _oracle(src: str, args: dict):
    env: dict = {}
    exec(compile(src, "<test-authored program>", "exec"), {"__builtins__": __builtins__}, env)   # noqa: S102
    return json.loads(json.dumps(env["f"](**json.loads(json.dumps(args)))))


@pytest.mark.parametrize("i", range(len(PROGRAMS)))
def test_differential_against_cpython(i):
    src, args = PROGRAMS[i]
    assert check_source(src, "f", names=RUNTIME_NAMES) == []
    out = run_interp({"f": src}, "f", args, lambda a, k: {"refused": "no broker"}, names=RUNTIME_NAMES)
    assert out["ok"], out
    assert out["result"] == _oracle(src, args)


# ----------------------------------------------------------------------------------------------- 2 helpers / broker
def _run(src: str, args: dict | None = None, *, name: str = "f", grant=("list_contacts", "send_email", "get_message"),
         ref: str = "toy.t1", sources: dict | None = None, **kw):
    env = ToyEnv(ref)
    broker = EffectBroker(env.execute, list(grant), key_fn=lambda a, k: a,
                          is_write=lambda a, k: a in ToyAdapter.write_tools, **kw)
    run = run_sandboxed(sources or {name: src}, name, args or {}, broker, backend="interp",
                        limits=SkillLimits(wall_s=10))
    return run, env, broker


def test_toy_skill_runs_like_the_child_runtime():
    run, env, broker = _run(SEND_SKILL, {"to": "ann@a.example", "subject": "Renewal", "body": "b"},
                            name="email_contact")
    assert run.ok and run.backend == "interp" and run.result == {"id": "m1001"} and run.violations == []
    assert [a for a, _ in env.log] == ["send_email", "get_message"]
    assert [(x["key"], x["verdict"], x["write"]) for x in broker.log] == [("send_email", "executed", True),
                                                                           ("get_message", "executed", False)]
    assert run.actions == broker.log and "no OS isolation" in run.isolation


def test_require_and_tool_error_and_observations_are_parsed():
    run, env, _ = _run(SEND_SKILL, {"to": "nobody", "subject": "s", "body": "b"}, name="email_contact")
    assert not run.ok and run.error_type == "PreconditionFailed" and "email address" in run.error and env.log == []
    src = '''def f(mid: str) -> dict:
    try:
        call("get_message", id=mid)
    except ToolError as e:
        failed = str(e)
    c = call("list_contacts")
    return {"failed": failed, "n": len(c["contacts"]), "first": c["contacts"][0]["email"], "type": isinstance(c, dict)}
'''
    run, _, _ = _run(src, {"mid": "nope"})
    assert run.ok and run.result["n"] == 2 and run.result["first"] == "ann@a.example" and run.result["type"]
    assert run.result["failed"].startswith("get_message failed: ") and "not found" in run.result["failed"]
    # an uncaught ToolError fails the run with its own class (as in _child.py)
    run, _, _ = _run('def f() -> dict:\n    return call("get_message", id="nope")\n')
    assert not run.ok and run.error_type == "ToolError" and run.error.startswith("get_message failed")


def test_json_helpers_and_namespaces():
    src = '''def f(text: str) -> dict:
    d = json_loads(text)
    d["n"] += 1
    return {"compact": json_dumps(d), "sorted": json_dumps(d, sort_keys=True), "pretty": json_dumps([1], indent=2),
            "unicode": json_dumps({"k": "é"})}
'''
    run, _, _ = _run(src, {"text": '{"z": [1, 2.5, null, true], "n": 1}'})
    assert run.ok, run.error
    assert run.result == {"compact": '{"z": [1, 2.5, null, true], "n": 2}',
                          "sorted": '{"n": 2, "z": [1, 2.5, null, true]}', "pretty": "[\n  1\n]",
                          "unicode": '{"k": "é"}'}
    # the v1 namespace has no next / json_dumps: a NameError where it is reached, after the actions before it
    v1 = 'def f() -> dict:\n    c = call("list_contacts")\n    return next(iter(c["contacts"]))\n'
    env = ToyEnv("toy.t1")
    broker = EffectBroker(env.execute, ["list_contacts"], key_fn=lambda a, k: a, is_write=lambda a, k: False)
    run = run_sandboxed({"f": v1}, "f", {}, broker, namespace="v1", backend="interp")
    assert not run.ok and run.error_type == "NameError" and "next" in run.error and len(env.log) == 1
    broker = EffectBroker(env.execute, ["list_contacts"], key_fn=lambda a, k: a, is_write=lambda a, k: False)
    assert run_sandboxed({"f": v1}, "f", {}, broker, namespace="swm2", backend="interp").result["id"] == "c1"
    assert set(NAMESPACES) == {"swm2", "v1"}


def test_composition_goes_through_the_same_broker():
    comp = '''def email_two(a: str, b: str, subject: str, body: str) -> dict:
    """Send the same email to two contacts with the component skill."""
    first = email_contact(a, subject, body)
    second = email_contact(to=b, subject=subject, body=body)
    return {"ids": [first["id"], second["id"]]}
'''
    sources = {"email_contact": SEND_SKILL, "email_two": comp}
    args = {"a": "ann@a.example", "b": "bob@b.example", "subject": "s", "body": "b"}
    run, env, broker = _run("", args, name="email_two", sources=sources)
    assert run.ok and run.result == {"ids": ["m1001", "m1002"]}, run.error
    assert [a for a, _ in env.log] == ["send_email", "get_message"] * 2 and len(broker.log) == 4
    # the composite's budget is the one broker's budget: nested calls are counted too
    run, env, broker = _run("", args, name="email_two", sources=sources, max_actions=3)
    assert not run.ok and run.error_type == "ActionRefused" and "action budget of 3 exhausted" in run.error
    assert len(env.log) == 3 and any("budget" in v for v in run.violations)
    # a component that is not interpretable is simply not callable (the entry still loads, then fails closed)
    bad = dict(sources, email_contact="import os\ndef email_contact(to):\n    return 1\n")
    run, env, _ = _run("", args, name="email_two", sources=bad)
    assert not run.ok and run.error_type == "NameError" and env.log == []


def test_dry_run_stops_at_the_first_write():
    run, env, broker = _run(SEND_SKILL, {"to": "ann@a.example", "subject": "s", "body": "b"}, name="email_contact",
                            dry_run=True)
    assert not run.ok and broker.reached_write and env.log == [] and run.error_type == "ActionRefused"
    assert "dry run" in run.error


def test_the_fake_template_writer_output_is_interpretable():
    """The scripted synthesis stand-in of the component tests (fakes.TemplateSkillWriter) writes dialect code the
    interpreter accepts."""
    user = ('UNIT to turn into a skill: the write at step 1 (tool:refund_order)\n'
            '[step 0] get_order {"order_id": "o1"}\n[step 1] refund_order {"order_id": "o1", "amount": 5.0}\n'
            'the tools are: get_order, refund_order.')
    ans = fakes.TemplateSkillWriter._unit(user)
    assert ans and check_source(ans["code"], ans["name"], names=RUNTIME_NAMES) == []


# ----------------------------------------------------------------------------------------------- 3 recorded skills
def _recorded() -> list[tuple[str, str]]:
    out = []
    for line in RECORDED.read_text().splitlines():
        try:
            d = json.loads(json.loads(line)["text"])
        except (ValueError, KeyError):
            continue                                    # truncated / non-JSON outputs hold no skill
        if isinstance(d, dict) and d.get("code") and d.get("name"):
            out.append((d["name"], d["code"]))
    return out


@pytest.mark.skipif(not RECORDED.exists(), reason="recorded synthesis calls absent")
def test_recorded_real_skills_are_interpretable_or_rejected_with_a_reason():
    skills = _recorded()
    assert len(skills) == 36
    ok, rejected = 0, []
    for name, code in skills:
        problems = check_source(code, name, names=RUNTIME_NAMES)
        if problems:
            assert all(("line " in p or "name" in p) and len(p) > 20 for p in problems), problems
            rejected.append((name, problems[:3]))
        else:
            ok += 1
            # and it really loads and starts: with no broker the first call() is refused (fail closed), a require
            # fails first, or bad placeholder arguments are a TypeError -- never an interpreter error
            out = run_interp({name: code}, name, {}, lambda a, k: {"refused": "no broker"}, names=RUNTIME_NAMES,
                             limits=InterpLimits(wall_s=5))
            assert out["error_type"] != "InterpreterError" and out["error_type"] != "SkillValidationError", out
    print(f"\nINTERP COVERAGE of recorded real skills: {ok}/{len(skills)} interpretable; rejected: {rejected}")
    assert ok + len(rejected) == 36
    assert ok >= 34, rejected                           # measured: 36/36
