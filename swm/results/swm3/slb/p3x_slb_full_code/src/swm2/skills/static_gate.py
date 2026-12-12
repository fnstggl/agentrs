"""Stage 5, the static gate S (diagnosis §4.2 stage 5, §4.5 amendment 6).

Checks, with the severity that a failure carries:

| check | severity | what |
|---|---|---|
| dialect | reject | v1's AST validator (one function; no imports, dunders, classes, global, async, yield) |
| names | reject | every name read resolves in the EXACT runtime namespace (``dialect.NAMESPACES``) or is a bound local, a parameter or an admitted skill (composition) -- would have caught ``next`` in the pilot |
| signature | reject (swm2) / flag (v1 import) | typed parameters; the tool schema is generated from them |
| effects | reject | every ``call`` has a literal tool, and every fetch a literal method and a static host |
| tools | reject | every plain tool exists in the environment |
| grounding | reject | every fetch template addresses exactly one agent-visible catalogue endpoint |
| bodies | reject (swm2) / flag (v1 import) | bodies and query params are dicts, not JSON built from strings (P1) |
| body-fields | flag | dict body keys are documented fields of the endpoint |
| literals | hold | no literal copied from the source instance's observations (1 instance; step-aware: observed before the agent wrote it), or equal to -- or containing -- a value that varies across instances (>= 2 instances, anti-unification); a zero-parameter skill with writes holds on any instance literal (1 instance) |
| composition | reject | composed skills are admitted; the record's effects are the union of its own and theirs |
| post | reject | no vacuous ``check`` (a condition that reads nothing, e.g. ``check(True)``) |
| interp | reject (backend interp / interp-proc) / flag (nsbox) | the code is inside the interpretable dialect (interp.check_source: node whitelist, method whitelist, no attribute access) |

A "hold" lets the candidate run L1 for diagnosis but blocks admission (stage 4: "the candidate is held at
candidate"). Every write effect gets ``post_kind``: "readback" when the environment adapter has an agent-visible
read-back probe for that endpoint AND the skill itself follows the write with a check that depends on a READ action
made after it (dialect.post_analysis; review fix 7: a ``check`` on the write's own response or a constant does not
count), else "request-equivalence" (route capped at advise until L3).
"""
from __future__ import annotations

import ast
import dataclasses
import re
from typing import Any, Iterable

from .dialect import (NAMESPACES, DialectError, extract_effects, helper_misuse, post_analysis, unresolved_names,
                      v1_check)
from .record import Effect, SkillRecord
from .signature import Signature, SignatureError, signature_from_source

SEVERITIES = ("reject", "hold", "flag", "info")


@dataclasses.dataclass
class Check:
    name: str
    ok: bool
    severity: str
    detail: str = ""


@dataclasses.dataclass
class GateReport:
    checks: list[Check]
    effects: list[Effect] = dataclasses.field(default_factory=list)
    uses: list[str] = dataclasses.field(default_factory=list)
    signature: Signature | None = None
    literals: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    pre: list[str] = dataclasses.field(default_factory=list)
    post: list[str] = dataclasses.field(default_factory=list)
    post_kind: str = "none"
    post_analysis: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(c.ok for c in self.checks if c.severity == "reject")

    @property
    def holds(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if not c.ok and c.severity == "hold"]

    @property
    def rejections(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if not c.ok and c.severity == "reject"]

    @property
    def flags(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if not c.ok and c.severity == "flag"]

    def failed(self, name: str) -> bool:
        return any(c.name == name and not c.ok for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "rejections": self.rejections, "holds": self.holds, "flags": self.flags,
                "checks": [dataclasses.asdict(c) for c in self.checks], "uses": self.uses,
                "post_kind": self.post_kind, "literals": self.literals}


def _effects(ext_effects: list, adapter: Any, catalogue: Any, uncovered: Iterable[int] = ()
             ) -> tuple[list[Effect], list[str], list[str], list[str]]:
    """``uncovered``: lines of writes that no read-back check of the skill follows (dialect.post_analysis)."""
    effects, ungrounded, unknown_tools, body_field_flags = [], [], [], []
    tools = set(adapter.tool_names())
    unc = set(uncovered)
    for x in ext_effects:
        if not x.method:                                    # a plain tool
            if x.tool not in tools:
                unknown_tools.append(x.tool)
                continue
            write = bool(adapter.is_write(x.tool, {}))
            rb = adapter.has_readback(f"tool:{x.tool}") and x.lineno not in unc
            effects.append(Effect(key=x.key, catalogue_id=f"tool:{x.tool}", write=write,
                                  post_kind=("readback" if rb else "request-equivalence") if write else ""))
            continue
        ids = catalogue.ground(x.key)
        if len(ids) != 1:
            ungrounded.append(f"{x.key} -> {ids or 'no endpoint'}")
            continue
        entry = catalogue.by_id[ids[0]]
        write = not entry.is_read
        if x.body_fields and entry.body_fields:
            extra = [f for f in x.body_fields if f not in entry.body_fields]
            if extra:
                body_field_flags.append(f"{entry.id}: undocumented body field(s) {extra}")
        rb = adapter.has_readback(entry.id) and x.lineno not in unc
        effects.append(Effect(key=x.key, method=x.method, url_template=x.url_template, catalogue_id=entry.id,
                              body_fields=list(x.body_fields), write=write,
                              post_kind=("readback" if rb else "request-equivalence") if write else ""))
    return effects, ungrounded, unknown_tools, body_field_flags


def static_gate(code: str, name: str, adapter: Any, *, namespace: str = "swm2", mode: str = "swm2",
                param_docs: dict[str, str] | None = None, callable_skills: dict[str, SkillRecord] | None = None,
                literals: Iterable[dict[str, Any]] | None = None, n_instances: int = 1,
                varying_values: Iterable[str] = (), arg_values: Iterable[str] = (),
                backend: str | None = None) -> GateReport:
    """Run the static gate on a skill's source. ``callable_skills``: admitted skills it may compose (name ->
    record). ``literals``: ``discovery.classify_literals`` output for the source trace(s). ``varying_values``:
    request values that differ across the instances (``generalize.anti_unify``). ``arg_values``: the string values
    of the record's L1 (source-instance) arguments."""
    checks: list[Check] = []
    callable_skills = dict(callable_skills or {})
    rep = GateReport(checks)
    # audit INT2-8: the size and nesting depth of the source are bounded at parse, BEFORE any recursive walk of it
    # (v1's validator, the extractors below): a generated 10,000-term expression is a rejection, not a
    # RecursionError out of the gate
    from .interp import UnsupportedSyntax, _parse
    try:
        _parse(code)
    except UnsupportedSyntax as e:
        if not str(e).startswith("syntax error"):       # a syntax error keeps the dialect check's own wording
            checks.append(Check("dialect", False, "reject", str(e)))
            return rep
    try:
        v1_check(code, name)
        checks.append(Check("dialect", True, "reject"))
    except DialectError as e:
        checks.append(Check("dialect", False, "reject", str(e)))
        return rep
    except RecursionError:
        checks.append(Check("dialect", False, "reject", "the source is too deeply nested"))
        return rep
    avail = set(NAMESPACES[namespace]) | set(callable_skills)
    missing = unresolved_names(code, avail, name)
    checks.append(Check("names", not missing, "reject",
                        "; ".join(f"name {n!r} (line {ln}) is not defined in the {namespace} skill runtime"
                                  for n, ln in missing)))
    # review 3 (R1, R3): a helper alias or a frame walk hides requests from static extraction (pre-filter only;
    # the broker's runtime contract is what bounds the writes)
    misuse = helper_misuse(code, name)
    checks.append(Check("helpers", not misuse, "reject", "; ".join(misuse[:4])))
    # the skill must be runnable by the executor that will run it: under an interpreter backend (sandbox_exec:
    # "interp", "interp-proc") code outside the interpretable dialect is rejected here, with the construct and its
    # line, instead of failing every L1 run; under nsbox (full Python) the same finding is only a portability flag
    from .interp import RESERVED_NAMES, check_source
    from .sandbox_exec import backend_family, select_backend
    if name in RESERVED_NAMES:
        # audit INT-2b: a skill named like a runtime helper / builtin (check, call, len ...) would shadow it for
        # every skill that composes it -- refused under every backend (only added when it fails)
        checks.append(Check("reserved", False, "reject",
                            f"{name!r} is a name of the skill runtime: a skill cannot be named after it"))
    not_interp = check_source(code, name)
    checks.append(Check("interp", not not_interp,
                        "reject" if backend_family(select_backend(backend)) == "interp" else "flag",
                        ("not interpretable by backend interp (rewrite with plain data, the listed methods and "
                         "f-strings): " + "; ".join(not_interp[:6])) if not_interp else ""))
    try:
        sig = signature_from_source(code, name, param_docs=param_docs, require_annotations=(mode == "swm2"))
        rep.signature = sig
        checks.append(Check("signature", not sig.untyped, "reject" if mode == "swm2" else "flag",
                            f"untyped parameter(s) {sig.untyped}" if sig.untyped else ""))
    except SignatureError as e:
        checks.append(Check("signature", False, "reject" if mode == "swm2" else "flag", str(e)))
    ext = extract_effects(code, name, fetch_tool=adapter.fetch_tool or "\0", skill_names=set(callable_skills))
    rep.pre, rep.post = ext.requires, ext.checks
    checks.append(Check("effects", not ext.unresolved, "reject", "; ".join(ext.unresolved)))
    catalogue = adapter.catalogue()

    def is_write_key(key: str) -> bool:
        if " " not in key:
            return bool(adapter.is_write(key, {}))
        ids = catalogue.ground(key)
        return not (len(ids) == 1 and catalogue.by_id[ids[0]].is_read)
    pa = post_analysis(code, name, is_write_key, fetch_tool=adapter.fetch_tool or "\0")
    rep.post_analysis = dataclasses.asdict(pa)
    checks.append(Check("post", not pa.vacuous, "reject",
                        f"vacuous check(s) at line(s) {pa.vacuous}: a post-condition must test what the skill read"
                        if pa.vacuous else ""))
    effects, ungrounded, unknown_tools, bf = _effects(ext.effects, adapter, catalogue, pa.uncovered_writes)
    checks.append(Check("tools", not unknown_tools, "reject",
                        f"unknown tool(s) {sorted(set(unknown_tools))}" if unknown_tools else ""))
    checks.append(Check("grounding", not ungrounded, "reject",
                        "; ".join(f"route does not resolve to exactly one documented endpoint: {u}"
                                  for u in ungrounded)))
    stringy = [f"line {x.lineno}: {x.key} body is {x.body_kind}" for x in ext.effects
               if x.body_kind == "string"] + \
              [f"line {x.lineno}: {x.key} params is {x.params_kind}" for x in ext.effects if x.params_kind == "string"]
    checks.append(Check("bodies", not stringy, "reject" if mode == "swm2" else "flag",
                        ("JSON built from strings (pass a dict; it breaks on quotes and newlines): " + "; ".join(stringy))
                        if stringy else ""))
    checks.append(Check("body-fields", not bf, "flag", "; ".join(bf)))
    # literals (stage 4 / 5e)
    lits = list(literals or [])
    rep.literals = lits
    n_params = len(rep.signature.params) if rep.signature is not None else None
    if n_instances <= 1:
        copied = sorted({x["value"] for x in lits if x.get("cls") == "observation"})
        checks.append(Check("literals", not copied, "hold",
                            f"literal(s) copied from source-instance observations {copied}: make them parameters "
                            "or read them at run time" if copied else ""))
        # review fix 4: a zero-parameter skill that writes reproduces its one source instance when its literals
        # come from that instance (task text, the agent's own requests, or what it read)
        # review 2 fix 7: an identifier copied from the task instruction (an email, an account, a phone number, an
        # id), or a literal that contains one (an upper-cased alias, a token claim or label), is source-instance data
        ids = sorted({x["value"] for x in lits if x.get("instr_ids")})
        checks.append(Check("literals-instruction-id", not ids, "hold",
                            f"literal(s) that are or contain identifiers from the task instruction {ids[:6]}: make "
                            "them parameters or read them at run time" if ids else ""))
        if n_params == 0 and any(e.write for e in effects):
            inst = sorted({x["value"] for x in lits
                           if x.get("cls") in ("instruction", "agent-arg", "observation")})
            checks.append(Check("literals-zero-param", not inst, "hold",
                                f"zero-parameter skill whose literals are source-instance data {inst[:6]}: it "
                                "can only reproduce its source instance" if inst else ""))
    else:
        # anti-unification: a literal equal to -- or containing (review fix 4: a recipient inside "To: ...") -- a
        # request value that differs across instances, or copied from the observations of some instances but absent
        # from others (the caller marks those "observation"), is instance data; vocabulary seen in every instance
        # ("observation-constant") is not
        from .dialect import extract_literals
        from .discovery import instance_fragment
        from .discovery import identifier_like
        # review 3: the documented URL vocabulary of the catalogue is never instance data (C4, G8a, R11 were held on
        # "values" / "spreadsheets"; generalize.anti_unify no longer pools URL segments either)
        vocab = catalogue.vocabulary() if hasattr(catalogue, "vocabulary") else frozenset()
        vv = {str(v).lower() for v in varying_values} - vocab
        vv_sub = {v for v in vv if instance_fragment(v)}
        # review 2 fix 7 (N4): a single varying WORD (a project name) inside a longer literal, as a whole word
        vv_word = {v for v in vv if len(v) >= 4 and re.fullmatch(r"[^\W\d_][\w-]*", v)}
        groups = [{str(v).lower() for v in g} - vocab
                  for g in getattr(varying_values, "groups", None) or [vv]]

        def inside_varying(lv: str) -> bool:
            """review 2 fix 7: an identifier-shaped literal contained in SOME values of a varying path but not in
            all of them (the source account inside its own <access_token:...> label)"""
            if not identifier_like(lv):
                return False
            return any(any(lv in v and lv != v for v in g) and any(lv not in v for v in g) for g in groups)
        memo = sorted({lit.value for lit in extract_literals(code, name)
                       if lit.context not in ("message", "return-key") and
                       (lit.value.lower() in vv or any(v in lit.value.lower() for v in vv_sub)
                        or any(re.search(r"(?<![\w-])" + re.escape(v) + r"(?![\w-])", lit.value.lower())
                               for v in vv_word)
                        or inside_varying(lit.value.lower()))} |
                      {x["value"] for x in lits if x.get("cls") == "observation" or x.get("instr_instance")})
        checks.append(Check("literals", not memo, "hold",
                            f"literal(s) that are instance data (vary across instances) {memo}: make them "
                            "parameters or read them at run time" if memo else ""))
    # review 2 fix 7 (N4): a body literal that contains, as whole words, the source instance's value of one of the
    # skill's own arguments hard-codes what the argument should carry ("Asana task created in Facilities (" with
    # project_name="Facilities"); defaults in the signature are not body literals
    from .dialect import extract_literals as _lits, parse_function as _pf
    try:
        _fn = _pf(code, name)
        _defaults = {(d.value, d.lineno) for d in list(_fn.args.defaults) + [x for x in _fn.args.kw_defaults if x]
                     if isinstance(d, ast.Constant) and isinstance(d.value, str)}
        # review 3 (R11): the allowed values of an enum check inside require(p in ("ROWS", "COLUMNS")) are not
        # memorised argument values
        _enums = {(e.value, e.lineno) for c in ast.walk(_fn) if isinstance(c, ast.Call)
                  and isinstance(c.func, ast.Name) and c.func.id == "require"
                  for cmp in ast.walk(c) if isinstance(cmp, ast.Compare)
                  and all(isinstance(o, (ast.In, ast.NotIn)) for o in cmp.ops)
                  for coll in cmp.comparators if isinstance(coll, (ast.Tuple, ast.List, ast.Set))
                  for e in coll.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
        _body = [x for x in _lits(code, name) if x.context not in ("message", "return-key")
                 and (x.value, x.lineno) not in _defaults and (x.value, x.lineno) not in _enums]
    except Exception:  # noqa: BLE001 -- unparsable code is rejected above
        _body = []
    avs = sorted({str(v).strip().lower() for v in arg_values if isinstance(v, str) and len(str(v).strip()) >= 4})
    memo_args = sorted({x.value for x in _body for v in avs
                        if re.search(r"(?<![\w-])" + re.escape(v) + r"(?![\w-])", x.value.lower())})
    checks.append(Check("literals-arg-value", not memo_args, "hold",
                        f"literal(s) containing the source instance's argument value(s) {memo_args[:6]}: use the "
                        "argument" if memo_args else ""))
    # composition (stage 5f / 11)
    uses = [n for n in ext.skill_calls if n != name]
    rep.uses = uses
    bad = [n for n in uses if callable_skills.get(n) is None or not callable_skills[n].admitted]
    checks.append(Check("composition", not bad, "reject",
                        f"composes non-admitted skill(s) {bad}" if bad else ""))
    for n in uses:
        comp = callable_skills.get(n)
        if comp is not None:
            for e in comp.effects:
                if e.key not in {x.key for x in effects}:
                    effects.append(dataclasses.replace(e, via=e.via or n))
    rep.effects = effects
    writes = [e for e in effects if e.write]
    kinds = {e.post_kind for e in writes}
    rep.post_kind = "none" if not writes else ("readback" if kinds == {"readback"} else
                                              "request-equivalence" if kinds == {"request-equivalence"} else "mixed")
    checks.append(Check("post", True, "info", f"post_kind={rep.post_kind}"))
    return rep


def apply_report(rec: SkillRecord, rep: GateReport) -> SkillRecord:
    """Copy what the gate established into the record (effects, signature, schema, pre/post, holds)."""
    rec.effects = rep.effects
    rec.uses = rep.uses
    if rep.signature is not None:
        rec.signature = rep.signature.to_dict()
        rec.tool_schema = rep.signature.json_schema()
    rec.pre, rec.post, rec.post_kind = rep.pre, rep.post, rep.post_kind
    rec.holds = rep.holds + list(rec.meta.get("case_holds") or [])     # holds found outside the gate survive
    rec.gate = rep.to_dict()
    from .record import LiteralInfo
    rec.literals = [LiteralInfo(x["value"], x["cls"], list(x.get("where") or [])) for x in rep.literals]
    return rec


__all__ = ["Check", "GateReport", "static_gate", "apply_report", "SEVERITIES"]
