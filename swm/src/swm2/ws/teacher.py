"""Trusted teacher for primitive invention (runs OUTSIDE the sandbox, with network access to the model API).

It builds prompts from failure data, calls the model through the session's guarded client, and returns proposal
TEXT. It NEVER executes, imports, evaluates, compiles, parses as code, or unpickles anything produced by the model
or by a sandboxed process:
  * model replies are handled with regular expressions only (`parse_reply`); the extracted source is stored and
    forwarded to the sandbox as a string;
  * everything read from the sandbox is JSON validated against a schema (`validate_request`, `validate_verdicts`):
    requests carry only opaque task uids, which must belong to EXPERIENCE tasks already seen by the stream; the
    demonstration grids put in the prompt come from the trusted task store (TRAIN pairs only), never from the
    sandbox;
  * the DSL listing is generated from the trusted, hand-written base table `dsl.PRIMS` (this process never installs
    a proposed primitive).
What is sent to the model: the DSL listing, signatures/docs of adopted and recently rejected proposals (with the
gate's reason), and the TRAIN pairs of the clustered failed experience tasks. Never: test inputs or outputs, task
ids, concept names / generator metadata, or anything from the evaluation, validation or target splits.
"""
from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import dsl

ARG_TYPES = ("G", "C", "I", "D")
RET_TYPES = ("G", "C", "I")
MAX_ARGS = 3
MAX_SOURCE = 4000
UID_RE = re.compile(r"^t[0-9a-f]{12}$")
PID_RE = re.compile(r"^r\d{1,4}c\d{1,2}s\d{1,2}$")
NAME_RE = re.compile(r"^n\d{1,4}$")
REASON_RE = re.compile(r"^[A-Za-z0-9_:/.\-]{1,80}$")
PROG_RE = re.compile(r"^[A-Za-z0-9_() $]{0,4000}$")

# ----------------------------------------------------------------------------------------------- validation


class SchemaError(ValueError):
    pass


def _req(cond, msg):
    if not cond:
        raise SchemaError(msg)


def is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def validate_grid(g) -> list:
    _req(isinstance(g, list) and 1 <= len(g) <= 30, "grid rows")
    w = None
    for row in g:
        _req(isinstance(row, list) and 1 <= len(row) <= 30, "grid row")
        w = len(row) if w is None else w
        _req(len(row) == w, "ragged grid")
        for v in row:
            _req(is_int(v) and 0 <= v <= 9, "grid value")
    return g


def validate_request(obj, allowed: dict, expect_round: int) -> dict:
    """allowed: uid -> 1-based stream position of the EXPERIENCE tasks of this run. Returns the normalised request
    {round, E, clusters: [(cid, [uid])]}. Every uid must be an experience task already seen (position <= E)."""
    _req(isinstance(obj, dict) and obj.get("kind") == "invent_request", "kind")
    _req(obj.get("round") == expect_round, "round")
    E = obj.get("E")
    _req(is_int(E) and 0 < E <= max(allowed.values(), default=0), "E")
    cl = obj.get("clusters")
    _req(isinstance(cl, list) and 1 <= len(cl) <= 8, "clusters")
    out, seen = [], set()
    for j, c in enumerate(cl):
        _req(isinstance(c, dict) and c.get("cid") == j, "cid")
        uids = c.get("uids")
        _req(isinstance(uids, list) and 1 <= len(uids) <= 5, "uids")
        for u in uids:
            _req(isinstance(u, str) and UID_RE.match(u) is not None, "uid format")
            _req(u in allowed and allowed[u] <= E, "uid not an experience task seen so far")
            _req(u not in seen, "uid repeated")
            seen.add(u)
        out.append((j, list(uids)))
    return {"round": expect_round, "E": E, "clusters": out}


def _small_dict(d, keys_int=(), keys_float=(), keys_reason=()) -> dict:
    out = {}
    if not isinstance(d, dict):
        return out
    for k in keys_int:
        if is_int(d.get(k)) and -10 ** 9 <= d[k] <= 10 ** 9:
            out[k] = d[k]
    for k in keys_float:
        if isinstance(d.get(k), (int, float)) and not isinstance(d.get(k), bool):
            out[k] = float(d[k])
    for k in keys_reason:
        if isinstance(d.get(k), str) and REASON_RE.match(d[k]):
            out[k] = d[k]
    return out


STAGE_KEYS = ("tried", "consistent", "verified", "verified_with")
DYN_INT = ("n_probes", "n_defined", "n_bad_return", "n_undefined", "n_timeout", "n_nondet", "n_distinct")
DYN_FLOAT = ("mean_ms", "max_ms", "cpu")


def validate_verdicts(obj, expect_round: int, pids: set) -> list:
    """Verdicts written by the sandbox: kept fields are typed numbers and regex-checked tags only."""
    _req(isinstance(obj, dict) and obj.get("kind") == "invent_verdicts" and obj.get("round") == expect_round,
         "verdict header")
    vs = obj.get("verdicts")
    _req(isinstance(vs, list) and len(vs) <= 64, "verdicts")
    out = []
    for v in vs:
        _req(isinstance(v, dict), "verdict")
        pid = v.get("pid")
        _req(isinstance(pid, str) and pid in pids, "verdict pid")
        _req(v.get("verdict") in ("adopted", "rejected", "probation"), "verdict value")
        ev = v.get("evicted")
        _req(ev is None or (isinstance(ev, str) and PID_RE.match(ev) is not None), "evicted pid")
        _req(isinstance(v.get("reason"), str) and REASON_RE.match(v["reason"]) is not None, "verdict reason")
        name = v.get("name")
        _req(name is None or (isinstance(name, str) and NAME_RE.match(name) is not None), "verdict name")
        out.append({"pid": pid, "verdict": v["verdict"], "reason": v["reason"], "name": name,
                    "stage1": _small_dict(v.get("stage1"), STAGE_KEYS), "stage2": _small_dict(v.get("stage2"),
                                                                                             STAGE_KEYS),
                    "dyn": {**_small_dict(v.get("dyn"), DYN_INT, DYN_FLOAT, ("reason", "alias_of"))},
                    "evicted": ev, **_small_dict(v, (), ("gate_cpu", "gate_wall"))})
    return out


def validate_probation(obj, expect_round: int, pids: set) -> dict:
    """Probation-pool events of a round (written by the sandbox before the round's request)."""
    _req(isinstance(obj, dict) and obj.get("kind") == "probation_events" and obj.get("round") == expect_round,
         "probation header")
    _req(is_int(obj.get("E")), "probation E")
    evs = obj.get("events")
    _req(isinstance(evs, list) and len(evs) <= 128, "probation events")
    out = []
    for e in evs:
        _req(isinstance(e, dict) and e.get("pid") in pids, "probation pid")
        _req(e.get("verdict") in ("kept", "adopted", "dropped"), "probation verdict")
        name = e.get("name")
        _req(name is None or (isinstance(name, str) and NAME_RE.match(name) is not None), "probation name")
        out.append({"pid": e["pid"], "verdict": e["verdict"], "name": name,
                    **_small_dict(e, ("checked", "hits", "verified", "entered_round", "entered_E"), ("cpu",))})
    pool = obj.get("pool")
    _req(isinstance(pool, list) and all(p in pids for p in pool), "probation pool")
    return {"round": expect_round, "E": obj["E"], "events": out, "pool": list(pool)}


# ----------------------------------------------------------------------------------------------- prompt


def _first_sentence(doc: str, cap: int = 150) -> str:
    d = " ".join((doc or "").split())
    m = re.match(r"(.+?\.)(\s|$)", d)
    s = m.group(1) if m else d
    return s if len(s) <= cap else s[:cap - 3] + "..."


def dsl_listing(prims: dict | None = None) -> str:
    """One line per base primitive (constants grouped), from the trusted hand-written table."""
    prims = dsl.PRIMS if prims is None else prims
    lines = []
    lits = [n for n in prims if dsl.is_color_lit(n)]
    if lits:
        lines.append("c0 .. c9 : C   colour literals (only colours occurring in the task are offered)")
    groups = {"int": [], "dir": [], "seg": []}
    for n, p in prims.items():
        if p.group in groups:
            groups[p.group].append(n)
    if "c_own" in prims:
        lines.append("c_own : C   the colour of the object an action is applied to (inside actions only)")
    if groups["int"]:
        lines.append(" ".join(groups["int"]) + " : I   integer constants " + ", ".join(n[1:] for n in groups["int"]))
    if groups["dir"]:
        lines.append(" ".join(groups["dir"]) + " : D   unit steps (dr, dc): up, down, left, right, diagonals")
    if groups["seg"]:
        lines.append(" ".join(groups["seg"]) + " : S   segmenters: same-colour 4/8-connected components (cc4, cc8), "
                     "multicolour components (mc4, mc8), one object per colour (col), one per cell (px)")
    for n, p in prims.items():
        if dsl.is_color_lit(n) or n == "c_own" or p.group in groups or p.group not in _BASE_GROUPS:
            continue
        sig = f"{n}({', '.join(p.args)}) -> {p.ret}" if p.args else f"{n} -> {p.ret}"
        lines.append(f"{sig}: {_first_sentence(p.doc)}")
    return "\n".join(lines)


_BASE_GROUPS = {"geom", "color", "region", "sym", "obj", "pred", "action", "int", "dir", "seg", "color_lit"}

SYSTEM = ("You extend a typed domain-specific language (DSL) used by a program-synthesis system for grid puzzles "
          "(ARC-style). You write one new, generic primitive at a time as a small pure Python function. Your "
          "function will be checked automatically and kept only if, composed with the existing DSL by an "
          "enumerative search, it makes several previously unsolved puzzles solvable.")

HELPERS = """Your function body may use only:
- np: a subset of numpy (array, asarray, copy, zeros, ones, full, zeros_like, ones_like, full_like, arange, where,
  unique, nonzero, argwhere, count_nonzero, sum, max, min, argmax, argmin, any, all, abs, sign, minimum, maximum,
  clip, rot90, flip, fliplr, flipud, transpose, roll, concatenate, stack, hstack, vstack, repeat, tile, pad, kron,
  sort, argsort, lexsort, cumsum, diff, isin, array_equal, logical_and/or/not/xor, mean, median, round, floor,
  ceil, diag, triu, tril, indices, eye, outer, bincount, reshape, ravel, take, delete, insert, split, prod,
  int8, int64, bool_, newaxis); arrays are capped at 100000 elements
- math: floor, ceil, gcd, sqrt, isqrt, hypot
- bg_of(g) -> int: background colour of grid g (its most common colour)
- objects(g, mode) -> list of objects of grid g (background cells excluded); mode is 'cc4' or 'cc8' (same-colour
  4/8-connected components), 'mc4' or 'mc8' (multicolour components), 'col' (one object per colour). Each object
  o has: o.rows, o.cols, o.colors (int arrays of its cells), o.size, o.color (majority colour), o.top, o.left,
  o.bottom, o.right (inclusive bounding box), o.height, o.width, o.mask (bool array height x width),
  o.patch (int array height x width, -1 outside the object)
- EvalError: raise EvalError("...") when the primitive is undefined on its inputs
- builtins: abs all any bool dict enumerate filter float int isinstance len list map max min range reversed
  round set sorted sum tuple zip divmod frozenset slice next iter callable
Not allowed: import, try/except, with, class, global, yield, the ** and << operators, f-strings, any name or
attribute starting with an underscore, open/exec/eval/getattr and similar, assigning to attributes, default
argument values, decorators and annotations."""

TYPES_DOC = """TYPES
G  grid: 2-D numpy int8 array, values 0-9, 1 to 30 rows and columns; background = its most common colour
C  colour: int 0-9 (the search fills it with colours occurring in the task, or bg/fg_most/fg_least/obj_color)
I  integer: small int (the search fills it with 1, 2, 3 or a count such as count_sel)
D  direction: tuple (dr, dc), one of the 8 unit steps
S, O, P, A: segmenter, object, predicate and action types, used by apply / keep / crop_sel / the_obj / count_sel"""


def render_grid(g) -> str:
    return "\n".join("".join(str(int(v)) for v in row) for row in g)


def reason_text(reason: str) -> str:
    r = reason or ""
    if r.startswith("utility:"):
        k = r.split(":", 1)[1].split("/")[0]
        return f"it made {k} previously unsolved task(s) solvable with a verified program (2 needed)"
    if r.startswith("dynamic:alias:"):
        return f"it behaved exactly like the existing primitive {r.split(':', 2)[2]} on test inputs"
    return {"dynamic:constant": "it returned the same value for every test input",
            "dynamic:identity": "it returned its grid argument unchanged",
            "dynamic:never_defined": "it raised errors on (almost) all test inputs",
            "dynamic:bad_return": "it returned invalid values (wrong type, size or colours)",
            "dynamic:slow": "it was too slow (> 10 ms per call)",
            "dynamic:nondeterministic": "it was not deterministic",
            "duplicate": "it duplicated an earlier proposal",
            "probation": "it solved only one task (kept on probation)"}.get(
        r, "it violated the code rules (" + r.split(":", 1)[-1] + ")" if r.startswith("static:") else r)


def build_prompt(tasks: list, adopted: list, rejected: list, tried: dict | None = None, v2: bool = False,
                 seed_first: bool = False) -> list:
    """tasks: [list of (input grid, output grid)] TRAIN pairs of each clustered failed task (lists of lists).
    adopted / rejected: [{"name"?, "args", "ret", "doc", "reason"?}] (trusted records). tried (v2): {task index:
    [earlier failed proposals that targeted that task]}. v2: ask for the stated instantiation per task and announce
    the execution feedback. seed_first (v3): tasks[0] is the TARGET (seed); the others are optional context.
    Returns chat messages."""
    parts = ["You are extending this DSL. A bottom-up enumerator composes the primitives below (filling typed "
             "parameters with constants or sub-programs) and keeps programs that reproduce every training pair.",
             "", TYPES_DOC, "", "EXISTING PRIMITIVES  name(argument types) -> return type: description",
             dsl_listing()]
    if adopted:
        parts += ["", "PRIMITIVES ALREADY ADDED FROM EARLIER PROPOSALS"]
        parts += [f"{a['name']}({', '.join(a['args'])}) -> {a['ret']}: {a['doc']}" for a in adopted]
    if rejected:
        parts += ["", "RECENTLY REJECTED PROPOSALS (do not propose these again)"]
        parts += [f"- ({', '.join(r['args'])}) -> {r['ret']}: {r['doc'] or '(no description)'} -- rejected because "
                  f"{reason_text(r['reason'])}" for r in rejected]
    parts += ["", "UNSOLVED TASKS (training pairs only; each grid is written as rows of colour digits)"]
    for k, pairs in enumerate(tasks):
        if seed_first and k == 0:
            parts.append("Task A (THE TARGET TASK)")
        elif seed_first:
            if k == 1:
                parts += ["OTHER FAILED TASKS THAT MAY SHARE STRUCTURE (optional context: a parameterisation that "
                          "also covers them is welcome but not required)"]
            parts.append(f"Task {chr(65 + k)} (optional)")
        else:
            parts.append(f"Task {chr(65 + k)}")
        for r in (tried or {}).get(k, [])[:3]:
            parts.append(f"(already tried for this task, failed: ({', '.join(r['args'])}) -> {r['ret']}: "
                         f"{r['doc'] or '(no description)'} -- {reason_text(r['reason'])})")
        for j, (gi, go) in enumerate(pairs):
            parts.append(f"pair {j + 1} input ({len(gi)}x{len(gi[0])}):")
            parts.append(render_grid(gi))
            parts.append(f"pair {j + 1} output ({len(go)}x{len(go[0])}):")
            parts.append(render_grid(go))
        parts.append("")
    parts += [("The current DSL cannot express the target task A. Propose ONE new generic, parameterised primitive "
               "that, composed with the existing primitives, would make it (and ideally tasks like the optional "
               "ones) expressible.") if seed_first else
              ("The current DSL cannot express these tasks. Propose ONE new generic, parameterised primitive that, "
               "composed with the existing primitives, would make tasks like these expressible."),
              "- Generic: do not hard-code the colours, sizes, counts or positions of these examples; use typed "
              "parameters (C, I, D or G) so the search can fill them in, or derive them from the input.",
              "- Signature: 1 to 3 arguments, each of type G, C, I or D; return type G, C or I.",
              "- A pure, deterministic function, fast (well under 10 ms on a 30x30 grid); must not modify its "
              "arguments; return a new array for G; raise EvalError when undefined.",
              "", HELPERS, ""]
    if not v2:
        parts += ["Answer with at most three sentences of explanation, then exactly one fenced code block of this "
                  "form:", "```python", "# sig: G C -> G", "def short_name(g, c):",
                  '    """One-line description."""', "    ...", "```"]
    else:
        letters = [chr(65 + k) for k in range(len(tasks))]
        which = ("For the target task A (required), and for any optional task it also covers, state"
                 if seed_first else "For EACH task above, state")
        parts += ["- Prefer a primitive that can be applied directly: first argument the input grid, result the output "
                  f"grid. {which} the parameter values under which f(input, *parameters) "
                  "reproduces that task's training outputs: one line per task inside the code block, after the sig "
                  "line, values in parameter order after the first grid argument (colours and integers as numbers, "
                  "directions as (dr, dc), an extra grid argument as x for the input grid; '()' if the primitive "
                  "takes only the grid), or 'none' if the primitive does not apply to that task directly.",
                  ("- Your function will be run with your parameters on task A's training inputs; you will get the "
                   "outputs back and up to two chances to revise it." if seed_first else
                   "- Your function will be run with these parameters on the training inputs; you will get the "
                   "outputs back and up to two chances to revise it."), "",
                  "Answer with at most three sentences of explanation, then exactly one fenced code block of this "
                  "form:", "```python", "# sig: G C D -> G"]
        parts += [f"# {L}: " + ("3, (0, 1)" if i == 0 else "5, (1, 0)" if i == 1 else "none")
                  for i, L in enumerate(letters)]
        parts += ["def short_name(g, c, d):", '    """One-line description."""', "    ...", "```"]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(parts)}]


# ----------------------------------------------------------------------------------------------- v2: feedback

DIR_VALUES = {tuple(v) for v in dsl.DIRS.values()}
ERR_TOKENS = frozenset(("EvalError timeout bad_return bad_params no_params not_direct IndexError ValueError "
                        "TypeError KeyError ZeroDivisionError AttributeError NameError UnboundLocalError "
                        "RecursionError MemoryError AssertionError OverflowError StopIteration RuntimeError "
                        "other").split())
NODE_TOKENS = frozenset(("import importfrom try trystar with asyncwith classdef global nonlocal yield yieldfrom "
                         "pow lshift joinedstr formattedvalue asyncfunctiondef await asyncfor match").split())
STATIC_TOKENS = frozenset(("syntax not_single_def name_mismatch arity too_long too_big fn_name nul type "
                           "def:extended_args def:decorated def:annotation attr:store attr:underscore kw:underscore "
                           "const:type const:long_str const:big_int name:forbidden name:underscore attr:forbidden "
                           "node:other "
                           "compile_error not_function").split()) | frozenset("node:" + t for t in NODE_TOKENS)
_INST_LINE = re.compile(r"^[ \t]*#[ \t]*([A-H])[ \t]*:[ \t]*(.*?)[ \t]*$", re.M)
_INST_TOK = re.compile(r"\(\s*-?\d+\s*,\s*-?\d+\s*\)|-?\d+|[A-Za-z_]+")


def parse_inst(text: str | None, args: list):
    """Stated parameters of one task -> typed JSON values (None = 'none' / not stated; 'invalid' otherwise)."""
    if text is None:
        return None
    t = text.strip().strip("[]")
    if t.lower() in ("none", "n/a", "-"):
        return None
    if len(args) == 1:                                 # only the grid: '()' or an empty line = no parameters
        return [] if t.replace(" ", "") in ("", "()", "x", "input") else "invalid"
    if not t:
        return None
    toks = _INST_TOK.findall(t)
    rest = _INST_TOK.sub("", t).replace(",", "").replace(" ", "").replace("\t", "")
    if rest or len(toks) != len(args) - 1:
        return "invalid"
    out = []
    for a, tok in zip(args[1:], toks):
        if a == "G":
            if tok.lower() not in ("x", "input", "g", "grid"):
                return "invalid"
            out.append("x")
        elif a in ("C", "I"):
            if not re.fullmatch(r"-?\d+", tok) or not 0 <= int(tok) <= (9 if a == "C" else 30):
                return "invalid"
            out.append(int(tok))
        else:
            m = re.fullmatch(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", tok)
            if not m or (int(m.group(1)), int(m.group(2))) not in DIR_VALUES:
                return "invalid"
            out.append([int(m.group(1)), int(m.group(2))])
    return out


def validate_feedback(obj, expect_round: int, expect_turn: int, expect: dict) -> dict:
    """expect: key -> [(uid, n train pairs)]. Keeps only validated grids, fixed tokens and counts."""
    _req(isinstance(obj, dict) and obj.get("kind") == "feedback" and obj.get("round") == expect_round
         and obj.get("turn") == expect_turn, "feedback header")
    items = obj.get("items")
    _req(isinstance(items, list) and len(items) <= 16, "feedback items")
    out = {}
    for it in items:
        _req(isinstance(it, dict) and it.get("key") in expect and it["key"] not in out, "feedback key")
        st = it.get("static")
        _req(st is None or st in STATIC_TOKENS, "static token")
        err = it.get("error")
        _req(err in (None, "timeout", "crash"), "feedback error")
        tasks = it.get("tasks")
        _req(isinstance(tasks, list), "feedback tasks")
        if st is not None or err is not None:
            _req(tasks == [], "tasks after a failure")
        else:
            _req(len(tasks) == len(expect[it["key"]]), "feedback task count")
        rows = []
        for t, (uid, n) in zip(tasks, expect[it["key"]]):
            _req(isinstance(t, dict) and t.get("uid") == uid, "feedback uid")
            pairs = t.get("pairs")
            _req(isinstance(pairs, list) and len(pairs) == n, "feedback pairs")
            ps = []
            for p in pairs:
                _req(isinstance(p, dict), "pair")
                g, e = p.get("grid"), p.get("err")
                if g is not None:
                    _req(e is None, "grid and error")
                    validate_grid(g)
                else:
                    _req(e in ERR_TOKENS, "error token")
                ps.append({"grid": g, "err": e})
            _req(is_int(t.get("best")) and 0 <= t["best"] <= n, "best count")
            rows.append({"uid": uid, "pairs": ps, "best": t["best"], "n": n})
        out[it["key"]] = {"static": st, "error": err, "tasks": rows}
    return out


_STATIC_TEXT = {"syntax": "a syntax error", "not_single_def": "the block must contain exactly one def",
                "arity": "the def's parameters do not match the sig line", "name:forbidden": "a forbidden name",
                "attr:forbidden": "a forbidden attribute",
                "name:underscore": "a name starting with an underscore (only _ alone is allowed)", "attr:underscore": "an attribute starting with _",
                "attr:store": "assigning to an attribute", "def:extended_args": "default/extra arguments",
                "const:long_str": "a long string constant", "const:big_int": "a large integer constant",
                "name_mismatch": "the def name does not match"}


def _fmt_inst(v) -> str:
    if v is None:
        return "none"
    if v == "invalid":
        return "invalid"
    return ", ".join("x" if x == "x" else f"({x[0]}, {x[1]})" if isinstance(x, list) else str(x) for x in v)


def repair_message(fb: dict, inst: list, expected: list, seed_first: bool = False) -> tuple:
    """fb: validated feedback of one proposal; inst: stated values per task (in task order); expected: TRAIN outputs
    per task (trusted). Returns (message text, matched per task, done?). v2: feedback on every shown task, done when
    all match. seed_first (v3): the message concerns the seed (task A) only, done when the seed matches; matches on
    the optional tasks are still counted (for the record), never shown."""
    if seed_first:
        return _repair_seed(fb, inst, expected)
    if fb["static"] is not None:
        why = _STATIC_TEXT.get(fb["static"], fb["static"].replace(":", " ").replace("_", " "))
        return (f"FEEDBACK: your code was rejected by the automatic code checker ({why}) and was not run. Follow "
                "the rules above and answer in the same format.", [0] * len(expected), False)
    if fb["error"] is not None:
        return ("FEEDBACK: running your function did not finish in time. Make it simpler and faster; answer in the "
                "same format.", [0] * len(expected), False)
    lines, matched = ["FEEDBACK: your function was run with the parameters you stated, on each task's training "
                      "inputs."], []
    for k, (t, iv, exp) in enumerate(zip(fb["tasks"], inst, expected)):
        letter = chr(65 + k)
        ok = [p["grid"] is not None and p["grid"] == y for p, y in zip(t["pairs"], exp)]
        matched.append(sum(ok))
        if all(ok):
            lines.append(f"Task {letter}: all {t['n']} pairs match; keep this behaviour.")
            continue
        errs = {p["err"] for p in t["pairs"]}
        if errs & {"no_params", "bad_params", "not_direct"}:
            what = ("no parameters stated" if "no_params" in errs else "the stated parameters were invalid for the "
                    "signature" if "bad_params" in errs else "the function is not of the form f(input grid, "
                    "*parameters) -> grid")
            lines.append(f"Task {letter}: {what}.")
        else:
            lines.append(f"Task {letter} (parameters: {_fmt_inst(iv)}):")
            for j, (p, good) in enumerate(zip(t["pairs"], ok)):
                if good:
                    lines.append(f"pair {j + 1} matches.")
                elif p["grid"] is not None:
                    g = p["grid"]
                    lines.append(f"pair {j + 1} does NOT match; your output ({len(g)}x{len(g[0])}):")
                    lines.append(render_grid(g))
                else:
                    lines.append(f"pair {j + 1}: error {p['err']}.")
        lines.append(f"Best over all parameter assignments (the task's colours, integers 0-9, the 8 directions): "
                     f"{t['best']} of {t['n']} pairs.")
    lines.append("Revise the function and/or the parameter lines so that f(input, *parameters) reproduces every "
                 "training output of every task. Keep it generic. Answer in the same format (at most three sentences, "
                 "then one code block with the sig line, one parameter line per task, and the def).")
    return "\n".join(lines), matched, all(m == t["n"] for m, t in zip(matched, fb["tasks"]))


def _repair_seed(fb: dict, inst: list, expected: list) -> tuple:
    if fb["static"] is not None or fb["error"] is not None:
        msg, matched, _ = repair_message(fb, inst, expected, seed_first=False)
        return msg, matched, False
    matched = [sum(p["grid"] is not None and p["grid"] == y for p, y in zip(t["pairs"], exp))
               for t, exp in zip(fb["tasks"], expected)]
    t, iv, exp = fb["tasks"][0], inst[0], expected[0]
    seed_ok = matched[0] == t["n"]
    lines = ["FEEDBACK on the target task A: your function was run with the parameters you stated, on task A's "
             "training inputs."]
    if seed_ok:
        lines.append(f"All {t['n']} pairs of task A match.")
        return "\n".join(lines), matched, True
    errs = {p["err"] for p in t["pairs"]}
    if errs & {"no_params", "bad_params", "not_direct"}:
        lines.append("Task A: " + ("no parameters were stated" if "no_params" in errs else "the stated parameters "
                     "were invalid for the signature" if "bad_params" in errs else "the function is not of the form "
                     "f(input grid, *parameters) -> grid") + ".")
    else:
        lines.append(f"Parameters used: {_fmt_inst(iv)}.")
        for j, p in enumerate(t["pairs"]):
            if p["grid"] is not None and p["grid"] == exp[j]:
                lines.append(f"pair {j + 1} matches.")
            elif p["grid"] is not None:
                g = p["grid"]
                lines.append(f"pair {j + 1} does NOT match; your output ({len(g)}x{len(g[0])}):")
                lines.append(render_grid(g))
            else:
                lines.append(f"pair {j + 1}: error {p['err']}.")
    lines.append(f"Best over all parameter assignments (task A's colours, integers 0-9, the 8 directions): "
                 f"{t['best']} of {t['n']} pairs.")
    lines.append("Fix the mismatches on task A: revise the function and/or its parameter line so that "
                 "f(input, *parameters) reproduces every training output of task A. The signature may change if "
                 "needed. Keep it generic. Answer in the same format (at most three sentences, then one code block "
                 "with the sig line, the parameter line(s) and the def).")
    return "\n".join(lines), matched, False


# ----------------------------------------------------------------------------------------------- reply parsing

_FENCE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\n(.*?)```", re.S | re.I)
_SIG = re.compile(r"^[ \t]*(?:#[ \t]*)?sig(?:nature)?[ \t]*:[ \t]*(.*?)[ \t]*->[ \t]*([A-Za-z])[ \t]*$", re.M | re.I)
_DEF = re.compile(r"^def[ \t]+([A-Za-z][A-Za-z0-9_]{0,40})[ \t]*\(([^)]*)\)[ \t]*:", re.M)
_DOC = re.compile(r'^[ \t]+(?:"""|\'\'\')(.*?)(?:"""|\'\'\')', re.S | re.M)


def parse_reply(text: str, finish: str | None = None) -> dict:
    """Extract (signature, function name, doc, source) from a model reply with regular expressions only."""
    out = {"status": "failed", "fail_reason": "", "fn_name": None, "args": None, "ret": None, "doc": "",
           "source": None}
    if not isinstance(text, str) or not text.strip():
        out["fail_reason"] = "truncated" if finish == "max_tokens" else "empty"
        return out
    blocks = [b for b in _FENCE.findall(text) if re.search(r"^def[ \t]", b, re.M)]
    if not blocks:
        out["fail_reason"] = "truncated" if finish == "max_tokens" else "no_block"
        return out
    src = blocks[0].strip("\n")
    if len(src) > MAX_SOURCE:
        out["fail_reason"] = "too_long"
        return out
    sig = _SIG.search(src) or _SIG.search(text)
    if not sig:
        out["fail_reason"] = "no_signature"
        return out
    args = [a.upper() for a in re.split(r"[\s,]+", sig.group(1).strip().strip("()")) if a]
    ret = sig.group(2).upper()
    if not 1 <= len(args) <= MAX_ARGS or any(a not in ARG_TYPES for a in args) or ret not in RET_TYPES:
        out["fail_reason"] = "bad_signature"
        return out
    defs = _DEF.findall(src)
    if len(defs) != 1:
        out["fail_reason"] = "no_def" if not defs else "several_defs"
        return out
    fn_name, params = defs[0]
    if len([p for p in params.split(",") if p.strip()]) != len(args):
        out["fail_reason"] = "arity_mismatch"
        return out
    # source = from the def line on (comment lines before it are dropped; the sandbox checks the rest)
    inst = {k: v for k, v in _INST_LINE.findall(blocks[0][:blocks[0].find("def ")] if "def " in blocks[0] else "")}
    src = src[_DEF.search(src).start():]
    m = _DOC.search(src)
    doc = " ".join(m.group(1).split())[:200] if m else ""
    out.update(status="ok", fn_name=fn_name, args=args, ret=ret, doc=doc, source=src, inst_text=inst)
    return out


# ----------------------------------------------------------------------------------------------- teacher


class Teacher:
    """chat(messages) -> result with .text, .usage (prompt_tokens, completion_tokens, cost_usd), .raw. Exceptions
    from the client propagate (budget exceeded, model mismatch, API failure) except a refusal (RuntimeError
    'model refused ...'), which is recorded as a failed proposal."""

    def __init__(self, chat, store: Path, samples: int = 2, threads: int = 3, log=print):
        self.chat, self.store, self.samples, self.threads, self.log = chat, Path(store), samples, threads, log
        self.store.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _one(self, R: int, cid: int, s: int, messages: list, turn: int = 0) -> dict:
        pid = f"r{R}c{cid}s{s}"
        rec = {"pid": pid, "round": R, "cid": cid, "sample": s, "usd": 0.0, "tokens_in": 0, "tokens_out": 0,
               "finish": None, "wall": 0.0, "turn": turn, "text": ""}
        t0 = time.time()
        try:
            res = self.chat(messages)
        except RuntimeError as e:
            if type(e) is RuntimeError and str(e).startswith("model refused"):
                rec.update(parse_reply(""), fail_reason="refused", wall=time.time() - t0, usd=None)
                return rec
            raise
        rec["wall"] = time.time() - t0
        u = res.usage
        rec.update(usd=float(u.cost_usd), tokens_in=int(u.prompt_tokens), tokens_out=int(u.completion_tokens))
        try:
            rec["finish"] = (res.raw.get("choices") or [{}])[0].get("finish_reason")
        except AttributeError:
            rec["finish"] = None
        text = res.text if isinstance(res.text, str) else ""
        rec["text"] = text
        with self._lock:
            (self.store / f"reply_{pid}{'' if not turn else f'_t{turn}'}.txt").write_text(text)   # container only
        rec.update(parse_reply(text, rec["finish"]))
        return rec

    def call(self, R: int, cid: int, s: int, messages: list, turn: int) -> dict:
        return self._one(R, cid, s, messages, turn)

    def propose(self, R: int, clusters: list, adopted: list, rejected: list) -> list:
        """clusters: [(cid, [TRAIN pairs of each task])]. Returns one record per (cluster, sample), in order."""
        jobs = []
        for cid, tasks in clusters:
            msgs = build_prompt(tasks, adopted, rejected)
            (self.store / f"prompt_r{R}c{cid}.json").write_text(json.dumps(msgs))
            for s in range(self.samples):
                jobs.append((cid, s, msgs))
        with ThreadPoolExecutor(self.threads) as ex:
            futs = [ex.submit(self._one, R, cid, s, m) for cid, s, m in jobs]
            return [f.result() for f in futs]


def response_file(R: int, props: list) -> dict:
    """What the sandbox receives: the proposal text and its declared signature (no usage data needed)."""
    keep = ("pid", "cid", "sample", "status", "fail_reason", "fn_name", "args", "ret", "doc", "source")
    return {"kind": "invent_response", "round": R, "proposals": [{k: p.get(k) for k in keep} for p in props]}


__all__ = ["validate_request", "validate_verdicts", "validate_grid", "dsl_listing", "build_prompt", "parse_reply",
           "parse_inst", "validate_feedback", "repair_message", "validate_probation",
           "Teacher", "response_file", "reason_text", "SchemaError", "PROG_RE", "UID_RE", "NAME_RE", "REASON_RE"]
