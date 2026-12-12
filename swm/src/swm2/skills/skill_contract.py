"""SWM3: the first-class contract of a skill record (``SkillRecord.contract``; schema ``skills.contract/1``).

The runtime EFFECT contract of review 3 (contract.py, ``meta["contract"]``) stays what bounds the writes inside the
broker. This contract is declarative and sits beside it::

    {schema, version,
     params:        {name: {type, required}}                       typed parameters (signature.py)
     capabilities:  [effect keys]                                   what the broker must grant
     pre:           [{pred, src, id}]                               predicates.py, on observable state before the run
     effects:       [{op, write, count, count_param, retry_safe, reversible, post_kind, changes: [pred]}]
     post:          [{pred, src, id}]                               on observable state after the run
     invariants:    [{pred, src, id}]                               over the run's broker log (WritesWithin, ...)
     failure_modes: [{when, policy, retry_safe, ...}]               recovery policy per failure class
     dependencies:  {skills: [{name, version, digest}], map: [op], knowledge: [entry id]}
     interface:     {hash, ops: {capability: schema hash}, source}  the operation schemas it relies on
     provenance:    {derived_by, run_id, stage, backend, cases, sources}
     validation:    [{ts, run_id, stage, ok, cases: [{case, pre, post}]}]
     rejected:      [{pred, kind, src, why}]                        candidates that were not admitted
     opaque:        [text]}                                         require / check texts with no predicate form

Derivation (``build``), all deterministic:

(a) inference from the broker logs of the PASSING validation cases: a read before the first write whose response
    fixes the outcome becomes a precondition only if it GATES behaviour (a constructed violating case: the same run
    with that field of the response mutated makes no write); state shown by reads after the last write becomes
    postconditions (fields that follow a parameter, or that changed against the read before the write) and
    ``StateChanged`` effects; the writes give the invariants; parameter types come from the signature;
(b) the author's ``require`` / ``check`` calls, mapped to predicates where they are expressible
    (``static_predicates``; what is not expressible is listed in ``opaque`` and still enforced by the skill's own
    code);
(c) proposed predicates (``meta["proposed_contract"]``, e.g. from the synthesis model): admitted ONLY if TRUE on
    every passing case and, for a precondition, FALSE / UNKNOWN on at least one constructed violating case.

Every admitted predicate is TRUE on every passing validation case (checked on the broker logs: ``check_on_cases``).
The admission ladder runs that check again as a rung of its own (admission._contract_rung): a contract whose
postconditions do not hold on its own validation cases blocks admission.

NON-VACUITY (audit round 2; ``vacuity``, enforced by ``build`` on every predicate it keeps and by the admission rung
``check_on_cases`` on whatever contract is about to be stored), defined operationally on the passing cases:

* a postcondition / effect change is non-vacuous iff on at least one case it is NOT TRUE (FALSE or UNKNOWN) on the
  pre-state -- what was observable before the run's first write; before the run, for a run without a write -- and
  TRUE on the post-state: it is made true BY the skill. ``FieldEquals(read(k=X), k, X)`` (the read echoes its own
  argument) is refused outright;
* a precondition is non-vacuous iff it is not TRUE on at least one constructed violating case (``_violations``);
* an invariant is non-vacuous iff it is not TRUE on at least one constructed violating log (``_violating_logs``: the
  case plus one undeclared write; the case with every write made once more);
* the contract of a WRITING skill has at least one such postcondition or effect change; a contract with no
  precondition, postcondition, effect change or invariant "says nothing" and is refused.

Nothing here reads hidden state: the inputs are broker logs, coerced arguments, the agent-visible catalogue and,
optionally, the structural map.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import time
from typing import Any, Callable, Iterable

from . import predicates as P
from .contract import capability_of
from .dialect import DialectError, _single_assignments, call_sites, extract_effects, parse_function
from .record import SkillRecord
from .signature import Signature

SCHEMA = "skills.contract/1"
NORMATIVE = ("schema", "params", "capabilities", "pre", "effects", "post", "invariants", "failure_modes",
             "dependencies", "interface")
MUTATED = "⁣mutated⁣"
MAX_GATE_RUNS = 8
MAX_POST = 12
_PY_TYPES = {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "list": "array",
             "dict": "object"}
_ID_KEY = re.compile(r"^(id|gid|name|resourceName|.*_id|.*Id|.*_gid)$")


def contract_digest(contract: dict[str, Any]) -> str:
    """Digest of the normative part (not the provenance, validation history, version or rejected lists)."""
    return hashlib.sha256(json.dumps({k: contract.get(k) for k in NORMATIVE}, sort_keys=True,
                                     default=str).encode()).hexdigest()


def preds(contract: dict[str, Any], part: str) -> list[P.Pred]:
    return [P.parse(x["pred"]) for x in (contract or {}).get(part) or []]


def change_preds(contract: dict[str, Any]) -> list[P.Pred]:
    return [P.parse(c) for e in (contract or {}).get("effects") or [] for c in e.get("changes") or []]


def _item(pred: P.Pred, src: str) -> dict[str, Any]:
    return {"pred": pred.to_dict(), "src": src,
            "id": hashlib.sha256(pred.key().encode()).hexdigest()[:10]}


def _dedupe(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen, out = set(), []
    for x in items:
        if x["id"] not in seen:
            seen.add(x["id"])
            out.append(x)
    return out


# ----------------------------------------------------------------------------------------------- cases and contexts
def _case(c: Any) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    if isinstance(c, (tuple, list)):
        return str(c[0]), dict(c[1]), list(c[2])
    return str(c.case_id), dict(c.args), list(c.log)


def passing(cases: Iterable[Any]) -> list[tuple[str, dict[str, Any], list[dict[str, Any]]]]:
    return [_case(c) for c in cases if isinstance(c, (tuple, list)) or getattr(c, "verdict", "pass") == "pass"]


def _clean(log: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in e.items() if k in P.LOG_KEYS} for e in log]


def _first_write(log: list[dict[str, Any]]) -> int:
    return next((i for i, e in enumerate(log) if e.get("verdict") == "executed" and e.get("write")), len(log))


def pre_context(args: dict[str, Any], log: list[dict[str, Any]], caps: Iterable[str]) -> P.EvalContext:
    """What was observable before the first write of a logged run (log replay: no probe)."""
    log = _clean(log)
    return P.EvalContext(log=log[:_first_write(log)], args=args, capabilities=caps)


def post_context(args: dict[str, Any], log: list[dict[str, Any]], caps: Iterable[str],
                 change: Iterable[Any] = ()) -> P.EvalContext:
    """What was observable after a logged run; ``before`` is taken from the reads before its first write."""
    log = _clean(log)
    before = P.snapshot(change, P.EvalContext(log=log[:_first_write(log)], args=args, capabilities=caps))
    return P.EvalContext(log=log, args=args, capabilities=caps, before=before)


# ----------------------------------------------------------------------------------------------- non-vacuity
FOREIGN_WRITE = "__swm_undeclared_write__"


def state_before(args: dict[str, Any], log: list[dict[str, Any]], caps: Iterable[str]) -> P.EvalContext:
    """The PRE-STATE of a logged run for a postcondition: what was observable before its first write; for a run
    that wrote nothing, before the run made any call (an empty log). No ``before`` snapshot: a change predicate is
    UNKNOWN here."""
    log = _clean(log)
    fw = _first_write(log)
    return P.EvalContext(log=log[:fw] if fw < len(log) else [], args=args, capabilities=caps)


def vacuous_post(pred: Any, cases: list[tuple], caps: Iterable[str]) -> str:
    """"" when the postcondition is NON-VACUOUS: on at least one passing validation case it is not TRUE on the
    pre-state (FALSE or UNKNOWN) and TRUE on the post-state -- it is made true BY the skill. Else why not."""
    p = P.parse(pred)
    caps = list(caps)
    if p.op == "FieldEquals" and any(k == p["field"] and P._canon(v) == P._canon(p["value"])
                                     for k, v in p["entity"]["args"].items()):
        # "the record read by id X has id X": true of ANY answer to that read, whatever the skill did
        return "the read echoes its own argument: it is not made true by the skill (a tautology)"
    for _cid, args, log in cases:
        if P.evaluate(p, state_before(args, log, caps)).value is not P.TRUE and \
                P.evaluate(p, post_context(args, log, caps, [p])).value is P.TRUE:
            return ""
    return ("already TRUE before the skill's first write on every validation case: it is not made true by the "
            "skill (a tautology, or a fact the skill does not change)") if cases else "no validation case"


def vacuous_pre(pred: Any, cases: list[tuple], caps: Iterable[str]) -> str:
    """"" when the precondition is FALSIFIABLE: it is not TRUE on at least one constructed violating case
    (``_violations``: its parameters perturbed / emptied / removed / retyped, the reads before the write mutated,
    nothing observed and nothing declared). Else why not."""
    p = P.parse(pred)
    for case in cases[:3]:
        if any(P.evaluate(p, ctx).value is not P.TRUE for ctx in _violations(p, case, list(caps))):
            return ""
    return "TRUE on every constructed violating case: it excludes nothing" if cases else "no validation case"


def _violating_logs(log: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """What the skill COULD have done instead, for an invariant: the logged run plus one write outside every
    declared operation; and the logged run with each of its executed writes made once more."""
    log = _clean(log)
    foreign = {"action": FOREIGN_WRITE, "args": {}, "verdict": "executed", "ok": True, "key": FOREIGN_WRITE,
               "write": True, "obs": ""}
    again = [dict(e) for e in log if e.get("verdict") == "executed" and e.get("write")]
    return [log + [foreign]] + ([log + again] if again else [])


def vacuous_invariant(pred: Any, cases: list[tuple], caps: Iterable[str]) -> str:
    """"" when the invariant CONSTRAINS something the skill could do: it is not TRUE on at least one constructed
    violating log of a passing case (``_violating_logs``). ``WriteCountAtMost(999)`` constrains nothing."""
    p = P.parse(pred)
    caps = list(caps)
    for _cid, args, log in cases:
        for bad in _violating_logs(log):
            if P.evaluate(p, P.EvalContext(log=bad, args=args, capabilities=caps)).value is not P.TRUE:
                return ""
    return ("TRUE even when the run makes an undeclared write and repeats every write: it constrains nothing"
            if cases else "no validation case")


def writes_in(contract: dict[str, Any], cases: list[tuple] = ()) -> bool:
    """Is this the contract of a WRITING skill (a declared write effect, or a write executed in a case)?"""
    if any(e.get("write") for e in (contract or {}).get("effects") or []):
        return True
    return any(e.get("verdict") == "executed" and e.get("write") for _c, _a, log in cases for e in log)


def vacuity(contract: dict[str, Any], cases: Iterable[Any]) -> list[str]:
    """NON-VACUITY of a contract on its passing validation cases (audit round 2: SK-12, SK-13). -> the failures:

    * the contract says something at all (``nontrivial``);
    * every postcondition and effect change is non-vacuous (``vacuous_post``);
    * every precondition is falsifiable (``vacuous_pre``);
    * every invariant constrains something the skill could do (``vacuous_invariant``);
    * a WRITING skill has at least one (non-vacuous) postcondition or effect change."""
    cs = passing(cases)
    caps = list((contract or {}).get("capabilities") or [])
    out: list[str] = []
    if not nontrivial(contract) and not (contract or {}).get("invariants") and not change_preds(contract):
        out.append("the contract says nothing: no precondition, postcondition, effect change or invariant")
    if not cs:
        return out          # nothing to judge the predicates on (the admission rung itself requires a passing case)
    post = preds(contract, "post") + change_preds(contract)
    for p in post:
        why = vacuous_post(p, cs, caps)
        if why:
            out.append(f"vacuous postcondition {p.op}: {why}")
    for p in preds(contract, "pre"):
        why = vacuous_pre(p, cs, caps)
        if why:
            out.append(f"vacuous precondition {p.op}: {why}")
    for p in preds(contract, "invariants"):
        why = vacuous_invariant(p, cs, caps)
        if why:
            out.append(f"vacuous invariant {p.op}: {why}")
    if writes_in(contract, cs) and not post:
        out.append("a writing skill needs at least one postcondition (or effect change) that its write makes true")
    return out


def executable_errors(contract: dict[str, Any] | None, *, writes: bool) -> list[str]:
    """Why a stored contract cannot be what guards an execution ([] = it can). Checked at every use WITHOUT the
    validation cases (audit round 2, SK-03 / SK-04): the contract exists, has the schema, every predicate parses,
    its last validation on its own cases held, and -- for a writing skill -- it has at least one postcondition or
    effect change and an invariant (non-vacuity itself was established on the cases by the admission rung)."""
    c = contract or {}
    if not c:
        return ["the record carries no contract"]
    errs: list[str] = []
    if c.get("schema") != SCHEMA:
        errs.append(f"unknown contract schema {c.get('schema')!r}")
    try:
        n_post = len(preds(c, "post")) + len(change_preds(c))
        preds(c, "pre")
        n_inv = len(preds(c, "invariants"))
    except (P.PredicateError, AttributeError, TypeError, KeyError) as e:
        return errs + [f"the contract does not parse: {e}"[:200]]
    val = (c.get("validation") or [{}])[-1]
    if not val.get("ok"):
        errs.append("the contract's last validation on its own cases did not hold")
    if writes and not n_post:
        errs.append("the contract of a writing skill has no postcondition or effect change")
    if writes and not n_inv:
        errs.append("the contract of a writing skill has no invariant over its writes")
    return errs


def check_on_cases(contract: dict[str, Any], cases: Iterable[Any]) -> list[str]:
    """The admission rung: every precondition must be TRUE before, and every postcondition, effect change and
    invariant TRUE after, each passing validation case (on its broker log); and the contract must be NON-VACUOUS
    on those cases (``vacuity``). -> the failures ([] = it holds and says something)."""
    cases = list(cases)
    caps = contract.get("capabilities") or []
    out: list[str] = []
    changes = change_preds(contract)
    for cid, args, log in passing(cases):
        ctx = pre_context(args, log, caps)
        for p in preds(contract, "pre"):
            v = P.evaluate(p, ctx)
            if v.value is not P.TRUE:
                out.append(f"{cid}: precondition {p.op} is {v.value.value} on a passing case ({v.reason[:120]})")
        ctx = post_context(args, log, caps, changes)
        for part, ps in (("postcondition", preds(contract, "post")), ("effect", changes),
                         ("invariant", preds(contract, "invariants"))):
            for p in ps:
                v = P.evaluate(p, ctx)
                if v.value is not P.TRUE:
                    out.append(f"{cid}: {part} {p.op} is {v.value.value} on a passing case ({v.reason[:120]})")
    return out + vacuity(contract, cases)


# ----------------------------------------------------------------------------------------------- (b) static mapping
class _Static:
    """require / check conditions of a skill -> predicates, by symbolic evaluation of the simple cases."""

    def __init__(self, code: str, name: str | None, adapter: Any = None, capabilities: Iterable[str] | None = None):
        self.fn = parse_function(code, name)
        self.params = {a.arg for a in self.fn.args.args + self.fn.args.kwonlyargs}
        self.assigns = _single_assignments(self.fn)
        fetch = getattr(adapter, "fetch_tool", None) or "api_fetch"
        self.fetch = fetch
        ext = extract_effects(code, name, fetch_tool=fetch)
        self.keys = {(e.lineno, e.col): e for e in ext.effects}
        self.caps = list(capabilities) if capabilities is not None else list(dict.fromkeys(e.key for e in ext.effects))
        self.adapter = adapter
        self.sites: dict[int, dict[str, Any]] = {}
        for cs in call_sites(self.fn):
            e = self.keys.get((cs.lineno, cs.node.col_offset))
            if e is None:
                continue
            self.sites[id(cs.node)] = {"key": capability_of(e.key, self.caps), "tool": cs.tool, "line": cs.lineno,
                                       "kwargs": cs.kwargs, "write": self._is_write(e)}
        ws = [s["line"] for s in self.sites.values() if s["write"]]
        self.first_write = min(ws) if ws else 10 ** 9
        self.opaque: list[str] = []
        self.touched: list[int] = []            # source lines of the read sites the condition being mapped uses

    def _is_write(self, e: Any) -> bool:
        if e.method:
            if e.method != "GET" and self.adapter is not None:
                try:
                    ent = self.adapter.catalogue().entry_for(e.key)
                    if ent is not None and ent.is_read:
                        return False
                except Exception:  # noqa: BLE001
                    pass
            return e.method != "GET"
        if self.adapter is not None:
            try:
                return bool(self.adapter.is_write(e.tool, {}))
            except Exception:  # noqa: BLE001
                pass
        from .catalogue import READ_VERBS
        low = e.tool.lower()
        return not (any(low.startswith(v) or low.endswith(v) for v in READ_VERBS) or "encode" in low
                    or "decode" in low)

    # symbolic values: ("lit", v) | ("param", n) | ("call", site) | ("resp", site, path) | ("fmt", text, [sym])
    def sym(self, n: ast.AST | None, depth: int = 0) -> tuple | None:
        if n is None or depth > 8:
            return None
        if isinstance(n, ast.Constant):
            return ("lit", n.value)
        if isinstance(n, ast.Name):
            if n.id in self.params:
                return ("param", n.id)
            return self.sym(self.assigns.get(n.id), depth + 1) if n.id in self.assigns else None
        if isinstance(n, ast.Call):
            if id(n) in self.sites:
                return ("call", self.sites[id(n)])
            if isinstance(n.func, ast.Name) and n.func.id in ("str", "bool") and len(n.args) == 1:
                return self.sym(n.args[0], depth + 1)
            if isinstance(n.func, ast.Attribute):
                base = self.sym(n.func.value, depth + 1)
                if n.func.attr == "strip" and not n.args:
                    return base
                if n.func.attr == "get" and n.args and isinstance(n.args[0], ast.Constant):
                    return self._child(base, n.args[0].value)
            return None
        if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant):
            return self._child(self.sym(n.value, depth + 1), n.slice.value)
        if isinstance(n, ast.BoolOp) and isinstance(n.op, ast.Or) and all(
                isinstance(v, (ast.Constant, ast.List, ast.Dict, ast.Tuple)) for v in n.values[1:]):
            return self.sym(n.values[0], depth + 1)                 # ``x or ""`` / ``x or []``
        if isinstance(n, (ast.BinOp, ast.JoinedStr)):
            parts = self._parts(n, depth)
            if parts is not None and any(not isinstance(x, str) for x in parts):
                text = "".join(x.replace("{", "{{").replace("}", "}}") if isinstance(x, str) else "{}"
                               for x in parts)
                return ("fmt", text, [x for x in parts if not isinstance(x, str)])
            if parts is not None:
                return ("lit", "".join(parts))
        return None

    def _parts(self, n: ast.AST, depth: int) -> list | None:
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            a, b = self._parts(n.left, depth), self._parts(n.right, depth)
            return None if a is None or b is None else a + b
        if isinstance(n, ast.JoinedStr):
            out: list = []
            for v in n.values:
                x = self._parts(v.value if isinstance(v, ast.FormattedValue) else v, depth)
                if x is None or (isinstance(v, ast.FormattedValue) and (v.conversion != -1 or v.format_spec)):
                    return None
                out += x
            return out
        s = self.sym(n, depth + 1)
        if s is None or s[0] in ("call",):
            return None
        return [str(s[1])] if s[0] == "lit" else [s]

    @staticmethod
    def _child(base: tuple | None, k: Any) -> tuple | None:
        if base is None or isinstance(k, bool) or not isinstance(k, (str, int)):
            return None
        tok = f"[{k}]" if isinstance(k, int) else str(k)
        if isinstance(k, str) and not re.fullmatch(r"[^.\[\]]+", k):
            return None
        if base[0] == "call":
            return ("resp", base[1], tok)
        if base[0] == "resp":
            return ("resp", base[1], base[2] + (tok if tok.startswith("[") else "." + tok))
        return None

    def expr(self, s: tuple | None) -> dict[str, Any] | None:
        """A value expression for a symbolic value (None: not expressible)."""
        if s is None:
            return None
        if s[0] == "lit":
            return P.Lit(s[1])
        if s[0] == "param":
            return P.Param(s[1])
        if s[0] == "resp" and s[1]["write"]:
            return P.Response(s[1]["key"], s[2])
        if s[0] == "fmt":
            args = [self.expr(x) for x in s[2]]
            return None if any(a is None for a in args) else {"fmt": s[1], "args": args}
        return None

    def entity(self, site: dict[str, Any]) -> dict[str, Any] | None:
        if site["write"] or site["tool"] is None:
            return None
        self.touched.append(site["line"])
        args: dict[str, Any] = {}
        for k, node in site["kwargs"].items():
            e = self._arg(node)
            if e is None:
                return None
            args[k] = e
        return {"type": site["key"], "action": site["tool"], "args": args}

    def _arg(self, node: ast.AST) -> dict[str, Any] | None:
        if isinstance(node, ast.Dict) and all(isinstance(k, ast.Constant) for k in node.keys):
            vals = {str(k.value): self._arg(v) for k, v in zip(node.keys, node.values)}
            return None if any(v is None for v in vals.values()) else {"obj": vals}
        if isinstance(node, ast.Name) and node.id not in self.params and isinstance(self.assigns.get(node.id), ast.Dict):
            return self._arg(self.assigns[node.id])
        return self.expr(self.sym(node))

    # conditions
    def truthy(self, s: tuple | None) -> P.Pred | None:
        if s is None:
            return None
        if s[0] == "param":
            return P.ParamNonEmpty(s[1])
        if s[0] in ("resp", "call"):
            site, path = s[1], (s[2] if s[0] == "resp" else "")
            if site["write"]:
                return P.ResponseHas(site["key"], path)
            ent = self.entity(site)
            if ent is None:
                return None
            return P.FieldMatches(ent, path, r"\S") if path else P.EntityExists(ent)
        return None

    def cond(self, n: ast.AST) -> P.Pred | None:
        if isinstance(n, ast.BoolOp):
            parts = [self.cond(v) for v in n.values]
            if isinstance(n.op, ast.And):
                parts = [x for x in parts if x is not None]         # dropping a conjunct only weakens the predicate
                return None if not parts else parts[0] if len(parts) == 1 else P.And(parts)
            return None if any(x is None for x in parts) else P.Or(parts)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            x = self.cond(n.operand)
            return None if x is None else P.Not(x)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            if n.func.id == "isinstance" and len(n.args) == 2:
                s = self.sym(n.args[0])
                ts = n.args[1].elts if isinstance(n.args[1], ast.Tuple) else [n.args[1]]
                names = [_PY_TYPES.get(t.id) if isinstance(t, ast.Name) else None for t in ts]
                if s is not None and s[0] == "param" and all(names):
                    ps = [P.ParamType(s[1], t) for t in names]
                    return ps[0] if len(ps) == 1 else P.Or(ps)
                if s is not None and s[0] in ("call", "resp") and "object" in names:
                    return self.truthy(s)
                return None
            if n.func.id in ("bool", "len") and len(n.args) == 1:
                return self.truthy(self.sym(n.args[0]))
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            return self._compare(n.left, n.ops[0], n.comparators[0])
        return self.truthy(self.sym(n))

    def _compare(self, left: ast.AST, op: ast.cmpop, right: ast.AST) -> P.Pred | None:
        if isinstance(left, ast.Call) and isinstance(left.func, ast.Name) and left.func.id == "len" and \
                isinstance(right, ast.Constant) and right.value == 0 and isinstance(op, (ast.Gt, ast.NotEq)):
            return self.truthy(self.sym(left.args[0])) if left.args else None
        a, b = self.sym(left), self.sym(right)
        if isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)) and b == ("lit", None) or \
                (isinstance(op, (ast.Eq, ast.NotEq)) and b == ("lit", "")):
            t = self.truthy(a)
            return None if t is None else (P.Not(t) if isinstance(op, (ast.Is, ast.Eq)) else t)
        if isinstance(op, (ast.In, ast.NotIn)):
            out = self._contains(a, b, right)
            return None if out is None else (P.Not(out) if isinstance(op, ast.NotIn) else out)
        cmp = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}.get(type(op))
        if cmp is None or a is None or b is None:
            return None
        flip = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}
        for x, y, c in ((a, b, cmp), (b, a, flip[cmp])):
            ey = self.expr(y)
            if x[0] == "param" and ey is not None and y[0] in ("lit", "param"):
                return P.ParamCompare(x[1], c, ey)
            if x[0] == "resp" and not x[1]["write"] and ey is not None and c in ("==", "!="):
                ent = self.entity(x[1])
                if ent is not None:
                    q = P.FieldEquals(ent, x[2], ey)
                    return q if c == "==" else P.Not(q)
        return None

    def _contains(self, a: tuple | None, b: tuple | None, right: ast.AST) -> P.Pred | None:
        ea = self.expr(a)
        if a is not None and a[0] == "lit" and isinstance(a[1], str) and b is not None and b[0] == "param":
            return P.ParamMatches(b[1], re.escape(a[1]))
        if isinstance(right, (ast.Tuple, ast.List, ast.Set)) and a is not None:
            vals = [self.expr(self.sym(e)) for e in right.elts]
            if any(v is None or "lit" not in v for v in vals):
                return None
            if a[0] == "param":
                return P.ParamIn(a[1], vals)
            if a[0] == "resp" and not a[1]["write"]:
                ent = self.entity(a[1])
                return None if ent is None else P.FieldIn(ent, a[2], vals)
        if b is not None and b[0] == "resp" and not b[1]["write"] and ea is not None:
            ent = self.entity(b[1])
            return None if ent is None else P.FieldEquals(ent, b[2] + "[*]", ea)
        return None

    def run(self) -> tuple[list[P.Pred], list[P.Pred]]:
        pre: list[P.Pred] = []
        post: list[P.Pred] = []
        calls = [n for n in ast.walk(self.fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id in ("require", "check") and n.args]
        for n in sorted(calls, key=lambda c: (c.lineno, c.col_offset)):
            self.touched = []
            try:
                p = self.cond(n.args[0])
            except P.PredicateError:
                p = None
            if p is None:
                self.opaque.append(f"{n.func.id}: {ast.unparse(n.args[0])[:160]}")
                continue
            uses_write = '"response"' in p.key() or p.op == "ResponseHas" or '"ResponseHas"' in p.key()
            lines = list(self.touched)
            if n.func.id == "require" and not uses_write and all(x < self.first_write for x in lines):
                pre.append(p)
            elif uses_write or (lines and all(x > self.first_write for x in lines)):
                post.append(p)
            else:
                self.opaque.append(f"{n.func.id} (reads on both sides of the write): {ast.unparse(n.args[0])[:120]}")
        return pre, post


def static_predicates(code: str, name: str | None = None, adapter: Any = None,
                      capabilities: Iterable[str] | None = None) -> dict[str, Any]:
    """(b): the author's ``require`` / ``check`` calls as predicates. -> {pre, post, opaque, n_require_check}."""
    try:
        st = _Static(code, name, adapter, capabilities)
        pre, post = st.run()
    except (DialectError, SyntaxError, RecursionError) as e:
        return {"pre": [], "post": [], "opaque": [f"not analysable: {e}"[:200]], "writes": [], "reads": []}
    return {"pre": pre, "post": post, "opaque": st.opaque,
            "writes": sorted({s["key"] for s in st.sites.values() if s["write"]}),
            "reads": sorted({s["key"] for s in st.sites.values() if not s["write"]})}


# ----------------------------------------------------------------------------------------------- (a) inference
def _scalar(v: Any) -> bool:
    return isinstance(v, (str, int, float, bool)) and v != ""


def _significant(v: Any) -> bool:
    if isinstance(v, bool) or v is None:
        return False
    return (isinstance(v, str) and len(v.strip()) >= 3) or (isinstance(v, (int, float)) and len(str(v)) >= 2)


def _leaves(x: Any, path: str = "", depth: int = 0, out: list | None = None, limit: int = 80) -> list[tuple[str, Any]]:
    out = [] if out is None else out
    if len(out) >= limit or depth > 5:
        return out
    if isinstance(x, dict):
        for k, v in x.items():
            if re.fullmatch(r"[^.\[\]]+", str(k)):
                _leaves(v, f"{path}.{k}" if path else str(k), depth + 1, out, limit)
    elif isinstance(x, list):
        for i, v in enumerate(x[:20]):
            _leaves(v, f"{path}[{i}]", depth + 1, out, limit)
    else:
        out.append((path, x))
    return out


def _star(path: str) -> str:
    return re.sub(r"\[\d+\]", "[*]", path)


def _ok_obs(e: dict[str, Any]) -> Any:
    return P._json(e.get("obs", "")) if e.get("ok") else None


def _expr_candidates(v: Any, args: dict[str, Any], prior: list[dict[str, Any]], caps: list[str]) -> list[str]:
    """Canonical JSON of every expression that explains value ``v`` in one run, most specific first."""
    out: list[dict[str, Any]] = []
    if isinstance(v, dict):
        return []
    for n, a in args.items():
        if not isinstance(a, (dict, list, bool)) and a is not None and a != "" and P.same(v, a) and type(v) is type(a):
            out.append(P.Param(n))
    last: dict[str, dict[str, Any]] = {}
    for e in prior:
        if e.get("verdict") == "executed" and e.get("ok"):
            last[capability_of(e["key"], caps)] = e
    if _significant(v):
        for cap, e in last.items():
            for path, x in _leaves(_ok_obs(e), limit=40):
                if not re.search(r"\[\d+\]", path) and P.same(v, x) and type(v) is type(x):
                    out.append(P.Response(cap, path))
    if isinstance(v, str) and len(v) >= 4:
        for n, a in args.items():
            if isinstance(a, str) and len(a) >= 3 and a != v and v.count(a) == 1:
                out.append({"fmt": v.replace("{", "{{").replace("}", "}}").replace(a, "{}", 1), "args": [P.Param(n)]})
        for cap, e in last.items():
            for path, x in _leaves(_ok_obs(e), limit=40):
                if isinstance(x, str) and len(x) >= 4 and x != v and v.count(x) == 1 and \
                        not re.search(r"\[\d+\]", path):
                    out.append({"fmt": v.replace("{", "{{").replace("}", "}}").replace(x, "{}", 1),
                                "args": [P.Response(cap, path)]})
    out.append(P.Lit(v))
    return list(dict.fromkeys(json.dumps(x, sort_keys=True, default=str) for x in out))


def _common_expr(samples: list[tuple[Any, dict[str, Any], list[dict[str, Any]]]], caps: list[str]) -> dict | None:
    """One expression that gives the observed value in EVERY run (samples: value, args, earlier log entries)."""
    cands = None
    for v, args, prior in samples:
        if isinstance(v, dict):
            subs = {}
            if not all(isinstance(s[0], dict) and set(s[0]) == set(v) for s in samples):
                return None
            for k in v:
                subs[k] = _common_expr([(s[0][k], s[1], s[2]) for s in samples], caps)
                if subs[k] is None:
                    return None
            return {"obj": subs}
        if isinstance(v, list):
            if not all(isinstance(s[0], list) and len(s[0]) == len(v) for s in samples):
                return None
            subs_l = [_common_expr([(s[0][i], s[1], s[2]) for s in samples], caps) for i in range(len(v))]
            return None if any(x is None for x in subs_l) else {"list": subs_l}
        c = _expr_candidates(v, args, prior, caps)
        cands = c if cands is None else [x for x in cands if x in c]
        if not cands:
            return None
    return json.loads(cands[0]) if cands else None


def _aligned(runs: list[list[tuple[int, dict[str, Any]]]], caps: list[str]) -> list[list[tuple[int, dict[str, Any]]]]:
    """Reads present in every run, matched by (capability, occurrence number): one list (a read per run) each."""
    per = []
    for run in runs:
        n: dict[str, int] = {}
        d = {}
        for i, e in run:
            cap = capability_of(e["key"], caps)
            d[(cap, n.get(cap, 0))] = (i, e)
            n[cap] = n.get(cap, 0) + 1
        per.append(d)
    keys = [k for k in per[0] if all(k in d for d in per)] if per else []
    return [[d[k] for d in per] for k in keys]


def _entity_of(group: list[tuple[int, dict[str, Any]]], cases: list[tuple], caps: list[str]) -> dict | None:
    e0 = group[0][1]
    if not all(e["action"] == e0["action"] and set(e["args"]) == set(e0["args"]) for _, e in group):
        return None
    args: dict[str, Any] = {}
    for k in e0["args"]:
        x = _common_expr([(e["args"][k], c[1], c[2][:i]) for (i, e), c in zip(group, cases)], caps)
        if x is None:
            return None
        args[k] = x
    return {"type": capability_of(e0["key"], caps), "action": e0["action"], "args": args}


def _mutate(v: Any) -> Any:
    if isinstance(v, bool):
        return not v
    if isinstance(v, (int, float)):
        return v + 7919
    return MUTATED


def _mutation_filter(adapter: Any, entity_action: str, entity_args: dict[str, Any], path: str,
                     only: Callable[[Any], bool]) -> Callable:
    """An ``EffectBroker.obs_filter``: the matching read, before any write, is answered with the leaves at ``path``
    that satisfy ``only`` replaced -- a constructed case in which the candidate precondition is violated."""
    want = P._canon(entity_args)

    def f(action: str, args: dict[str, Any], ok: bool, obs: Any, log: list[dict[str, Any]]) -> Any:
        if action != entity_action or P._canon(args) != want or not ok or \
                any(e.get("verdict") == "executed" and e.get("write") for e in log):
            return obs
        j = P._json(obs)
        if not isinstance(j, (dict, list)):
            return obs
        toks = re.findall(r"[^.\[\]]+|\[\d+\]|\[\*\]", path)

        def walk(x: Any, i: int) -> Any:
            if i == len(toks):
                return _mutate(x) if only(x) else x
            t = toks[i]
            if t == "[*]" and isinstance(x, list):
                return [walk(v, i + 1) for v in x]
            if t.startswith("[") and t != "[*]" and isinstance(x, list) and int(t[1:-1]) < len(x):
                k = int(t[1:-1])
                return x[:k] + [walk(x[k], i + 1)] + x[k + 1:]
            if isinstance(x, dict) and t in x:
                return {**x, t: walk(x[t], i + 1)}
            return x
        j = walk(j, 0)
        return json.dumps(j, ensure_ascii=False) if isinstance(obs, str) else j
    return f


def _gates(pred: P.Pred, case: tuple, rec: SkillRecord, validator: Any, sources: dict[str, str],
           namespace: str) -> bool:
    """Does the field a candidate precondition names decide the outcome? One run of the first passing case with the
    field mutated in the read's response: gating = the run made no successful write and did not claim success."""
    cid, args, log = case
    ctx = P.EvalContext(log=_clean(log)[:_first_write(log)], args=args)
    ent = pred["entity"]
    try:
        eargs = {k: P.resolve(v, ctx) for k, v in ent["args"].items()}
        want = P.resolve(pred["value"], ctx)
    except P._Unresolved:
        return False
    f = _mutation_filter(validator.adapter, ent["action"], eargs, pred["field"], lambda x: P.same(x, want))
    inst = next((c.instance_ref for c in rec.regression_cases if c.case_id == cid), None)
    if inst is None:
        return False
    run, mlog = validator.run_raw(rec, inst, args, sources, namespace=namespace, obs_filter=f)
    wrote = any(e.get("verdict") == "executed" and e.get("write") and e.get("ok") for e in mlog)
    return not wrote and not run.claimed_ok


class _Sink(list):
    """A list of predicates that takes constructors: a candidate that is not a well-formed predicate (an odd key
    or value in some response) is dropped, it does not abort the derivation."""

    def add(self, make: Callable[[], P.Pred]) -> bool:
        try:
            self.append(make())
            return True
        except P.PredicateError:
            return False


def infer(rec: SkillRecord, cases: list[tuple], adapter: Any, *, validator: Any = None,
          sources: dict[str, str] | None = None, namespace: str = "swm2") -> dict[str, Any]:
    """(a): entities, preconditions, postconditions, effect changes and response facts from the broker logs of the
    passing cases. Gating runs need ``validator`` and ``sources`` (without them no read becomes a precondition)."""
    caps = [e.key for e in rec.effects]
    out: dict[str, Any] = {"pre": [], "post": _Sink(), "changes": {}, "rejected": [], "via": None}
    if not cases:
        return out
    ex = [[(i, e) for i, e in enumerate(log) if e.get("verdict") == "executed"] for _, _, log in cases]
    writes = [[(i, e) for i, e in run if e.get("write")] for run in ex]
    has_write = all(w for w in writes)
    first = [w[0][0] if w else 10 ** 9 for w in writes]
    last = [w[-1][0] if w else -1 for w in writes]
    pre_reads = _aligned([[(i, e) for i, e in run if not e.get("write") and i < f and e.get("ok")]
                          for run, f in zip(ex, first)], caps)
    post_reads = _aligned([[(i, e) for i, e in run if not e.get("write") and i > la and e.get("ok")]
                           for run, la in zip(ex, last)], caps) if has_write else []
    gates = dict(rec.meta.get("contract_gates") or {})
    budget = MAX_GATE_RUNS
    pre_entities: dict[str, list] = {}
    for group in pre_reads:
        ent = _entity_of(group, cases, caps)
        if ent is None:
            continue
        pre_entities[P._canon(ent)] = group
        if out["via"] is None:
            out["via"] = {"action": ent["action"], "args": ent["args"]}
        data = [_ok_obs(e) for _, e in group]
        cands = _Sink()
        l0 = _leaves(data[0])
        for name in sorted(cases[0][1]):                         # (ii) a parameter's value somewhere in the response
            vals = [c[1].get(name) for c in cases]
            if not all(_significant(v) for v in vals):
                continue
            for sp in dict.fromkeys(_star(p) for p, x in l0 if P.same(x, vals[0])):
                if all(any(P.same(x, v) for x in P.values_at(d, sp)) for d, v in zip(data, vals)):
                    cands.add(lambda sp=sp, name=name: P.FieldEquals(ent, sp, P.Param(name)))
        for path, x in l0:                                       # (i) a constant field of the response
            if _scalar(x) and "[" not in path and all(P.values_at(d, path) == [x] for d in data) and \
                    not any(P.same(x, a) for a in cases[0][1].values() if not isinstance(a, (dict, list))):
                cands.add(lambda path=path, x=x: P.FieldEquals(ent, path, P.Lit(x)))
        for p in cands:
            k = p.key()
            if k not in gates:
                if validator is None or sources is None or budget <= 0:
                    out["rejected"].append({"pred": p.to_dict(), "kind": "pre", "src": "inferred",
                                            "why": "not tested for gating (no validator / budget)"})
                    continue
                budget -= 1
                gates[k] = bool(_gates(p, cases[0], rec, validator, sources, namespace))
            if gates[k]:
                out["pre"].append(p)
            else:
                out["rejected"].append({"pred": p.to_dict(), "kind": "pre", "src": "inferred",
                                        "why": "the skill's behaviour does not depend on it (mutation run)"})
    out["gates"] = gates
    for group in post_reads:
        ent = _entity_of(group, cases, caps)
        if ent is None:
            continue
        data = [_ok_obs(e) for _, e in group]
        before = pre_entities.get(P._canon(ent))
        l0 = _leaves(data[0])
        found = 0
        if before is not None:
            bdata = [_ok_obs(e) for _, e in before]
            for path, _x in l0:
                if "[" in path or len(out["post"]) >= MAX_POST:
                    continue
                a = [P.values_at(d, path) for d in data]
                b = [P.values_at(d, path) for d in bdata]
                if not all(len(v) == 1 and _scalar(v[0]) for v in a) or any(x == y for x, y in zip(a, b)):
                    continue
                to = _common_expr([(v[0], c[1], []) for v, c in zip(a, cases)], caps)
                frm = _common_expr([(v[0], {}, []) for v in b], caps) if all(len(v) == 1 for v in b) else None
                if to is None:
                    to = {"any": True}
                else:
                    out["post"].add(lambda path=path, to=to: P.FieldEquals(ent, path, to))
                ch = _Sink()
                if ch.add(lambda path=path, frm=frm, to=to: P.StateChanged(
                        ent, path, frm if frm is not None else {"any": True}, to)):
                    out["changes"].setdefault(ent["type"], []).extend(ch)
                    found += 1
        else:
            for name in sorted(cases[0][1]):
                vals = [c[1].get(name) for c in cases]
                if not all(_significant(v) for v in vals):
                    continue
                for p0, x in l0:
                    if not P.same(x, vals[0]) or len(out["post"]) >= MAX_POST:
                        continue
                    for path in (_star(p0),):          # inside a list: membership, never a validated position
                        if all(any(P.same(y, v) for y in P.values_at(d, path)) for d, v in zip(data, vals)):
                            found += int(out["post"].add(lambda path=path, name=name: P.FieldEquals(
                                ent, path, P.Param(name))))
                            break
        if P._needs_response(ent["args"]) or (found == 0 and before is None):
            out["post"].add(lambda: P.EntityExists(ent))
    for cap in sorted({capability_of(e["key"], caps) for w in writes for _, e in w}):   # facts of write responses
        per = [[e for _, e in w if capability_of(e["key"], caps) == cap and e.get("ok")] for w in writes]
        if not all(len(x) >= 1 for x in per):
            continue
        # every successful response of this write, in every case (a skill that makes the write several times -- a
        # loop over a list argument -- states the fact that holds for each of its responses)
        objs = [_ok_obs(e) for x in per for e in x]
        if not all(isinstance(o, dict) for o in objs):
            continue
        keys = [k for k in objs[0] if all(k in o and o[k] is not None for o in objs)
                and re.fullmatch(r"[^.\[\]]+", str(k))]
        for k in ([k for k in keys if _ID_KEY.match(str(k))] or keys)[:2]:
            out["post"].add(lambda k=k: P.ResponseHas(cap, str(k)))
    if not has_write:
        for group in pre_reads:
            ent = _entity_of(group, cases, caps)
            if ent is not None:
                out["post"].add(lambda: P.EntityExists(ent))
    return out


# ----------------------------------------------------------------------------------------------- (c) proposed
def _violations(pred: P.Pred, case: tuple, caps: list[str]) -> list[P.EvalContext]:
    """Constructed violating cases for a proposed precondition, from one passing case: each parameter it names
    perturbed (another value, empty, missing, another type), and every string the reads before the write returned
    replaced. None of them is the case the skill was validated on."""
    from .admission import _perturb
    _cid, args, log = case
    pre = _clean(log)[:_first_write(log)]
    out = []
    for n in sorted(P.params_of(pred) & set(args)):
        for v in (_perturb(args[n]), "", None, [args[n]]):
            out.append(P.EvalContext(log=pre, args={**args, n: v}, capabilities=caps))
        out.append(P.EvalContext(log=pre, args={k: v for k, v in args.items() if k != n}, capabilities=caps))

    def mut(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: mut(v) for k, v in x.items()}
        if isinstance(x, list):
            return [mut(v) for v in x]
        return _mutate(x) if isinstance(x, (str, int, float, bool)) else x
    mlog = []
    for e in pre:
        j = P._json(e.get("obs", ""))
        mlog.append({**e, "obs": json.dumps(mut(j)) if isinstance(j, (dict, list)) else MUTATED})
    out.append(P.EvalContext(log=mlog, args=args, capabilities=caps))
    out.append(P.EvalContext(log=[], args=args, capabilities=[]))
    return out


def admit_proposed(proposed: Any, cases: list[tuple], caps: list[str]) -> tuple[list[P.Pred], list[P.Pred],
                                                                                 list[dict[str, Any]]]:
    """(c): the proposed predicates that may enter the contract, and why the others may not."""
    pre: list[P.Pred] = []
    post: list[P.Pred] = []
    rejected: list[dict[str, Any]] = []
    if not isinstance(proposed, dict):
        return pre, post, rejected
    for kind in ("pre", "post"):
        for raw in proposed.get(kind) or []:
            def no(why: str) -> None:
                rejected.append({"pred": raw if isinstance(raw, dict) else str(raw)[:200], "kind": kind,
                                 "src": "proposed", "why": why[:300]})
            try:
                p = P.parse(raw)
            except P.PredicateError as e:
                no(f"not a predicate: {e}")
                continue
            if not cases:
                no("no passing validation case to check it on")
                continue
            bad = None
            for cid, args, log in cases:
                ctx = pre_context(args, log, caps) if kind == "pre" else post_context(args, log, caps, [p])
                v = P.evaluate(p, ctx)
                if v.value is not P.TRUE:
                    bad = f"{v.value.value} on passing case {cid}: {v.reason}"
                    break
            if bad:
                no(bad)
                continue
            why = vacuous_pre(p, cases, caps) if kind == "pre" else vacuous_post(p, cases, caps)
            if why:                             # audit round 2 (SK-12): a proposal must be non-vacuous either way
                no(why)
                continue
            (pre if kind == "pre" else post).append(p)
    return pre, post, rejected


# ----------------------------------------------------------------------------------------------- interface, deps
def retry_safe(cap: str, adapter: Any = None) -> bool:
    """Is repeating this write harmless? The adapter's word (``idempotent(capability)``) when it has one; else only
    the HTTP methods that are idempotent by definition. Anything else (POST, a plain tool) is NOT retried."""
    f = getattr(adapter, "idempotent", None)
    if callable(f):
        try:
            return bool(f(cap))
        except Exception:  # noqa: BLE001
            return False
    return cap.split(" ", 1)[0] in ("PUT", "DELETE")


def interface(capabilities: Iterable[str], adapter: Any, smap: Any = None) -> dict[str, Any]:
    """Hash of the operation schemas a skill relies on: the agent-visible catalogue entry of each capability and,
    where the structural map documents the operation, its documented parameters."""
    ops: dict[str, str] = {}
    source = "catalogue"
    try:
        cat = adapter.catalogue()
    except Exception:  # noqa: BLE001
        cat = None
    m = P._as_map(smap) if smap is not None else None
    for cap in sorted(set(capabilities)):
        ent = None
        if cat is not None:
            ent = cat.entry_for(cap) or cat.by_id.get(f"tool:{cap}")
        row: list[Any] = ["unknown", cap] if ent is None else [ent.id, ent.method, ent.url, sorted(ent.body_fields),
                                                              sorted(ent.query_params)]
        if m is not None:
            o = P._map_op(m, cap)
            if o is not None and o.get("doc_params"):
                row.append({"doc_params": sorted(o["doc_params"]), "kind": o.get("kind"), "read": o.get("read")})
                source = "catalogue+smap"
        ops[cap] = hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return {"hash": hashlib.sha256(json.dumps(ops, sort_keys=True).encode()).hexdigest()[:16], "ops": ops,
            "source": source}


def dependencies(rec: SkillRecord, library: Any = None, smap: Any = None) -> dict[str, Any]:
    skills = []
    for n in rec.uses:
        cur = library.current(n) if library is not None else None
        skills.append({"name": n, "version": cur.version if cur else None, "digest": cur.digest if cur else None})
    m = P._as_map(smap) if smap is not None else None
    ops = sorted(e.key for e in rec.effects if m is not None and P._map_op(m, e.key) is not None)
    return {"skills": skills, "map": ops, "knowledge": list(rec.meta.get("knowledge_deps") or [])}


def staleness(rec: SkillRecord, library: Any, adapter: Any, smap: Any = None) -> tuple[str, str]:
    """(reason code, detail) when the environment or a dependency changed since the contract was validated, else
    ("", ""). The interface is compared per capability, so a schema that the map only documents later does not count
    as a change of a hash that was taken from the catalogue alone."""
    c = rec.contract or {}
    if not c:
        return "", ""
    for d in (c.get("dependencies") or {}).get("skills") or []:
        cur = library.current(d["name"]) if library is not None else None
        if cur is None or not cur.admitted:
            return "DEPENDENCY_CHANGED", f"dependency {d['name']} is no longer admitted"
        # audit round 2 (SK-06): a dependency that is itself queued for revalidation, or whose stored status is
        # not supported, is not run inside this skill either
        pend = cur.meta.get("revalidate")
        if pend:
            return "DEPENDENCY_CHANGED", (f"dependency {d['name']} is queued for revalidation "
                                          f"({pend.get('code')}): not executed until its cases pass again")
        errs = library.status_errors(cur) if hasattr(library, "status_errors") else []
        if errs:
            return "DEPENDENCY_CHANGED", f"dependency {d['name']}: its stored status is not verified ({errs[0][:120]})"
        if d.get("digest") and (cur.digest != d["digest"] or cur.version != d.get("version")):
            return "DEPENDENCY_CHANGED", (f"dependency {d['name']} changed (v{d.get('version')} -> v{cur.version})")
    old = c.get("interface") or {}
    if old.get("ops"):
        now = interface(old["ops"], adapter, smap if old.get("source") == "catalogue+smap" else None)
        diff = sorted(k for k in old["ops"] if now["ops"].get(k) != old["ops"][k])
        if diff:
            return "INTERFACE_CHANGED", f"the schema of {diff[:4]} changed since validation (interface " \
                                        f"{old.get('hash')} -> {now['hash']})"
    return "", ""


# ----------------------------------------------------------------------------------------------- composites
def component_calls(rec: SkillRecord, components: Iterable[str]) -> list[dict[str, Any]]:
    """The calls a composite makes to its component skills, in source order: [{skill, args: {component parameter:
    expr over the COMPOSITE's parameters | None}}]. ``None``: the argument is not determined by the composite's
    parameters (it flows from an earlier step of the run). ``positional``: arguments given by position."""
    names = set(components)
    try:
        fn = parse_function(rec.code, rec.name)
    except (DialectError, SyntaxError):
        return []
    params = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    assigns = _single_assignments(fn)

    def expr(n: ast.AST, depth: int = 0) -> dict[str, Any] | None:
        if isinstance(n, ast.Constant):
            return P.Lit(n.value)
        if isinstance(n, ast.Name):
            if n.id in params:
                return P.Param(n.id)
            if n.id in assigns and depth < 6:
                return expr(assigns[n.id], depth + 1)
        return None
    out = []
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id in names]
    for n in sorted(calls, key=lambda c: (c.lineno, c.col_offset)):
        out.append({"skill": n.func.id, "args": {k.arg: expr(k.value) for k in n.keywords if k.arg},
                    "positional": [expr(a) for a in n.args], "opaque": any(k.arg is None for k in n.keywords)})
    return out


def _rebind(x: Any, mapping: dict[str, Any]) -> Any:
    """A component predicate over the COMPOSITE's parameters: ``{"param": n}`` -> ``mapping[n]`` (an expression);
    a ``Param*`` predicate's ``name`` -> the composite parameter it is bound to. Raises KeyError when a parameter
    the predicate needs is not determined by the composite's parameters."""
    if isinstance(x, dict):
        if set(x) == {"param"}:
            e = mapping[x["param"]]
            if e is None:
                raise KeyError(x["param"])
            return e
        d = {k: _rebind(v, mapping) for k, v in x.items()}
        if x.get("pred") in ("ParamType", "ParamNonEmpty", "ParamMatches", "ParamIn", "ParamCompare"):
            e = mapping[x["name"]]
            if not (isinstance(e, dict) and set(e) == {"param"}):
                raise KeyError(x["name"])          # bound to a constant or a flow: nothing to check on the caller
            d["name"] = e["param"]
        return d
    if isinstance(x, list):
        return [_rebind(v, mapping) for v in x]
    return x


def component_conditions(rec: SkillRecord, library: Any) -> list[dict[str, Any]]:
    """Audit round 2 (SK-05): what a composite must satisfy BEFORE its first write, from the contracts of the
    skills it calls. One row per component call, in source order::

        {skill, pre: [pred over the composite's parameters], establishes: [pred], deferred: [why]}

    ``establishes``: the component's FieldEquals postconditions and StateChanged targets, rebound the same way (a
    later component's precondition on that field is taken as established, as in planner.plan). ``deferred``: a
    precondition (or the whole call) that cannot be stated over the composite's parameters because an argument
    flows from an earlier step of the run -- it is NOT checked up-front (the component's own ``require`` still
    guards it inside the run, and the composite's postconditions are checked after)."""
    out: list[dict[str, Any]] = []
    if not rec.uses or library is None:
        return out
    for call in component_calls(rec, rec.uses):
        comp = library.current(call["skill"])
        row: dict[str, Any] = {"skill": call["skill"], "pre": [], "establishes": [], "deferred": []}
        out.append(row)
        if comp is None or not comp.contract:
            row["deferred"].append("the component has no contract")
            continue
        names = list((comp.contract.get("params") or {}))
        if not names and comp.signature:
            names = [p.name for p in Signature.from_dict(comp.signature).params]
        mapping: dict[str, Any] = {n: None for n in names}
        if call["opaque"]:
            row["deferred"].append("called with **kwargs: its arguments are not known statically")
            continue
        for n, e in zip(names, call["positional"]):
            mapping[n] = e
        mapping.update(call["args"])
        given = {n for n in names[:len(call["positional"])]} | set(call["args"])
        for part, dst in (("pre", row["pre"]),):
            for p in preds(comp.contract, part):
                if p.op.startswith("Param") and p["name"] not in given:
                    continue                    # an argument the composite leaves to the component's default
                try:
                    dst.append(P.parse(_rebind(p.d, mapping)))
                except KeyError as e:
                    row["deferred"].append(f"{p.op}: argument {e.args[0]!r} is bound inside the run")
                except P.PredicateError:
                    row["deferred"].append(f"{p.op}: not expressible over the composite's parameters")
        eff = [p for p in preds(comp.contract, "post") if p.op == "FieldEquals"]
        for ch in change_preds(comp.contract):
            if ch.op == "StateChanged" and ch["to"] is not None and "any" not in ch["to"]:
                eff.append(P.FieldEquals(ch["entity"], ch["field"], ch["to"]))
        for p in eff:
            try:
                row["establishes"].append(P.parse(_rebind(p.d, mapping)))
            except (KeyError, P.PredicateError):
                pass
    return out


# ----------------------------------------------------------------------------------------------- build
def _param_table(rec: SkillRecord) -> tuple[dict[str, Any], list[P.Pred]]:
    table: dict[str, Any] = {}
    pre: list[P.Pred] = []
    if not rec.signature:
        return table, pre
    pins = rec.meta.get("pinned_params") or {}
    for p in Signature.from_dict(rec.signature).params:
        t = p.schema.get("type") if isinstance(p.schema, dict) else None
        table[p.name] = {"type": t if isinstance(t, str) else "any", "required": bool(p.required),
                         "pinned": p.name in pins}
        if isinstance(t, str) and t in P.TYPES and p.required:
            pre.append(P.ParamType(p.name, t))
    return table, pre


def build(rec: SkillRecord, cases: Iterable[Any], adapter: Any, *, validator: Any = None,
          sources: dict[str, str] | None = None, library: Any = None, smap: Any = None, namespace: str = "swm2",
          stage: str = "", run_id: str = "") -> dict[str, Any]:
    """The record's contract from its passing validation cases (see the module docstring). Pure with respect to the
    record except ``meta["contract_gates"]`` (which mutation runs were already made)."""
    cs = passing(cases)
    caps = [e.key for e in rec.effects]
    wcaps = [e.key for e in rec.effects if e.write]
    params, type_pre = _param_table(rec)
    st = static_predicates(rec.code, rec.name, adapter, caps)
    inf = infer(rec, cs, adapter, validator=validator, sources=sources, namespace=namespace)
    if "gates" in inf:
        rec.meta = {**rec.meta, "contract_gates": inf["gates"]}
    p_pre, p_post, rejected = admit_proposed(rec.meta.get("proposed_contract"), cs, caps)
    rejected = inf["rejected"] + rejected

    def keep(ps: list[P.Pred], src: str, kind: str) -> list[dict[str, Any]]:
        out = []
        for p in ps:
            bad = None
            for cid, args, log in cs:
                ctx = pre_context(args, log, caps) if kind == "pre" else post_context(args, log, caps, [p])
                v = P.evaluate(p, ctx)
                if v.value is not P.TRUE:
                    bad = f"{v.value.value} on passing case {cid}: {v.reason}"
                    break
            if not bad:                         # audit round 2: only non-vacuous predicates enter the contract
                bad = vacuous_pre(p, cs, caps) if kind == "pre" else vacuous_post(p, cs, caps)
            if bad:
                rejected.append({"pred": p.to_dict(), "kind": kind, "src": src, "why": bad[:300]})
            else:
                out.append(_item(p, src))
        return out

    pre = [_item(p, "signature") for p in type_pre] + [_item(P.HasCapability(c), "effects") for c in caps]
    if inf["via"] is not None:
        avail = _Sink()
        for cap in wcaps:
            avail.add(lambda cap=cap: P.OperationAvailable(cap, inf["via"]))
        pre += keep(avail, "inferred", "pre")
    pre += keep(st["pre"], "require", "pre") + keep(inf["pre"], "inferred", "pre") + [_item(p, "proposed") for p in p_pre]
    post = keep(st["post"], "check", "post") + keep(inf["post"], "inferred", "post") + \
        [_item(p, "proposed") for p in p_post]
    ec = (rec.meta.get("contract") or {}).get("writes") or {}
    effects = []
    all_changes = [c for cl in inf["changes"].values() for c in cl]
    kept_changes = [x["pred"] for x in keep(all_changes, "inferred", "post")]
    for e in rec.effects:
        row: dict[str, Any] = {"op": e.key, "write": bool(e.write)}
        if e.write:
            rule = ec.get(e.key) or {}
            row.update({"count": [rule.get("min"), rule.get("max")], "count_param": rule.get("count_param", ""),
                        "retry_safe": retry_safe(e.key, adapter), "reversible": False, "post_kind": e.post_kind,
                        "via": e.via, "changes": kept_changes if e.key == (wcaps[-1] if wcaps else "") else []})
        effects.append(row)
    inv = [P.WritesWithin(wcaps)] if wcaps else [P.WriteCountAtMost(0)]
    for e in rec.effects:
        rule = ec.get(e.key) or {}
        if e.write and rule.get("max") is not None and not rule.get("count_param"):
            inv.append(P.WriteCountAtMost(int(rule["max"]), e.key))
    all_safe = bool(wcaps) and all(retry_safe(c, adapter) for c in wcaps)
    failure_modes = [
        {"when": "precondition_false", "policy": "return_to_agent", "writes_made": 0},
        {"when": "precondition_unknown", "policy": "probe_then_return_to_agent", "writes_made": 0},
        {"when": "failed_before_first_write", "policy": "return_to_agent", "retry_safe": True},
        {"when": "failed_after_write", "policy": "retry_once" if all_safe else "return_to_agent",
         "retry_safe": all_safe, "rollback": "none: this skill cannot undo a write it made"},
        {"when": "postcondition_false", "policy": "return_to_agent", "mark": "use failed (suspect)",
         "rollback": "none: this skill cannot undo a write it made"},
    ]
    prev = rec.contract or {}
    hist = list(prev.get("validation") or [])
    c: dict[str, Any] = {
        "schema": SCHEMA, "params": params, "capabilities": caps, "pre": _dedupe(pre), "effects": effects,
        "post": _dedupe(post), "invariants": [_item(p, "effects") for p in inv], "failure_modes": failure_modes,
        "dependencies": dependencies(rec, library, smap), "interface": interface(caps, adapter, smap),
        "rejected": rejected[:40], "opaque": st["opaque"][:40],
        "provenance": {"derived_by": "swm2.skills.skill_contract.build", "run_id": run_id, "stage": stage,
                       "backend": str(rec.meta.get("validated_backend") or ""), "cases": [x[0] for x in cs],
                       "sources": {s: sum(1 for x in _dedupe(pre) + _dedupe(post) if x["src"] == s)
                                   for s in ("signature", "effects", "require", "check", "inferred", "proposed")}},
    }
    fails = check_on_cases(c, cs)
    hist.append({"ts": time.time(), "run_id": run_id, "stage": stage, "ok": not fails,
                 "cases": [x[0] for x in cs], "failures": fails[:6]})
    c["validation"] = hist[-20:]
    same = bool(prev) and contract_digest(prev) == contract_digest(c)
    c["version"] = int(prev.get("version") or 0) + (0 if same else 1)
    return c


def nontrivial(contract: dict[str, Any]) -> bool:
    """More than the signature and the capability list: a precondition from a require / inference / proposal, or a
    postcondition."""
    pre = [x for x in contract.get("pre") or [] if x.get("src") not in ("signature", "effects")]
    return bool(pre) or bool(contract.get("post"))


def static_contract(code: str, name: str | None = None, adapter: Any = None) -> dict[str, Any]:
    """What can be said from the source alone (no validation run): parameter types, the mapped require / check
    predicates, the statically extracted effects. Used to report on recorded skills; never an admission input."""
    from .signature import signature_from_source
    st = static_predicates(code, name, adapter)
    params: dict[str, Any] = {}
    pre: list[dict[str, Any]] = []
    try:
        for p in signature_from_source(code, name).params:
            t = p.schema.get("type") if isinstance(p.schema, dict) else None
            params[p.name] = {"type": t if isinstance(t, str) else "any", "required": bool(p.required)}
            if isinstance(t, str) and t in P.TYPES and p.required:
                pre.append(_item(P.ParamType(p.name, t), "signature"))
    except Exception:  # noqa: BLE001 -- an unparsable signature leaves the parameter table empty
        pass
    pre += [_item(p, "require") for p in st["pre"]]
    post = [_item(p, "check" if p.op != "ResponseHas" else "require") for p in st["post"]]
    return {"schema": SCHEMA, "version": 0, "params": params, "capabilities": st["writes"] + st["reads"],
            "pre": _dedupe(pre), "post": _dedupe(post), "opaque": st["opaque"],
            "invariants": [_item(P.WritesWithin(st["writes"]), "effects")] if st["writes"] else [],
            "provenance": {"derived_by": "swm2.skills.skill_contract.static_contract"}}


__all__ = ["SCHEMA", "contract_digest", "preds", "change_preds", "pre_context", "post_context", "check_on_cases",
           "state_before", "vacuous_post", "vacuous_pre", "vacuous_invariant", "vacuity", "writes_in",
           "executable_errors", "component_calls", "component_conditions",
           "static_predicates", "infer", "admit_proposed", "interface", "dependencies", "staleness", "retry_safe",
           "build", "nontrivial", "static_contract", "passing"]
