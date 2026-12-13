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
| literals | hold | no literal copied from the source instance's observations (1 instance), or equal to a value that varies across instances (>= 2 instances, anti-unification) |
| composition | reject | composed skills are admitted; the record's effects are the union of its own and theirs |

A "hold" lets the candidate run L1 for diagnosis but blocks admission (stage 4: "the candidate is held at
candidate"). Every write effect gets ``post_kind``: "readback" when the environment adapter has an agent-visible
read-back probe for that endpoint, else "request-equivalence" (route capped at advise until L3).
"""
from __future__ import annotations

import dataclasses
from typing import Any, Iterable

from .dialect import NAMESPACES, DialectError, extract_effects, unresolved_names, v1_check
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


def _effects(ext_effects: list, adapter: Any, catalogue: Any) -> tuple[list[Effect], list[str], list[str], list[str]]:
    effects, ungrounded, unknown_tools, body_field_flags = [], [], [], []
    tools = set(adapter.tool_names())
    for x in ext_effects:
        if not x.method:                                    # a plain tool
            if x.tool not in tools:
                unknown_tools.append(x.tool)
                continue
            write = bool(adapter.is_write(x.tool, {}))
            effects.append(Effect(key=x.key, catalogue_id=f"tool:{x.tool}", write=write,
                                  post_kind=("readback" if adapter.has_readback(f"tool:{x.tool}") else
                                             "request-equivalence") if write else ""))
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
        effects.append(Effect(key=x.key, method=x.method, url_template=x.url_template, catalogue_id=entry.id,
                              body_fields=list(x.body_fields), write=write,
                              post_kind=("readback" if adapter.has_readback(entry.id) else "request-equivalence")
                              if write else ""))
    return effects, ungrounded, unknown_tools, body_field_flags


def static_gate(code: str, name: str, adapter: Any, *, namespace: str = "swm2", mode: str = "swm2",
                param_docs: dict[str, str] | None = None, callable_skills: dict[str, SkillRecord] | None = None,
                literals: Iterable[dict[str, Any]] | None = None, n_instances: int = 1,
                varying_values: Iterable[str] = ()) -> GateReport:
    """Run the static gate on a skill's source. ``callable_skills``: admitted skills it may compose (name ->
    record). ``literals``: ``discovery.classify_literals`` output for the source trace(s). ``varying_values``:
    request values that differ across the instances (``generalize.anti_unify``)."""
    checks: list[Check] = []
    callable_skills = dict(callable_skills or {})
    rep = GateReport(checks)
    try:
        v1_check(code, name)
        checks.append(Check("dialect", True, "reject"))
    except DialectError as e:
        checks.append(Check("dialect", False, "reject", str(e)))
        return rep
    avail = set(NAMESPACES[namespace]) | set(callable_skills)
    missing = unresolved_names(code, avail, name)
    checks.append(Check("names", not missing, "reject",
                        "; ".join(f"name {n!r} (line {ln}) is not defined in the {namespace} skill runtime"
                                  for n, ln in missing)))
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
    effects, ungrounded, unknown_tools, bf = _effects(ext.effects, adapter, catalogue)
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
    if n_instances <= 1:
        copied = sorted({x["value"] for x in lits if x.get("cls") == "observation"})
        checks.append(Check("literals", not copied, "hold",
                            f"literal(s) copied from source-instance observations {copied}: make them parameters "
                            "or read them at run time" if copied else ""))
    else:
        # anti-unification: a literal equal to a request value that differs across instances, or copied from the
        # observations of some instances but absent from others (the caller marks those "observation"), is
        # instance data; vocabulary seen in every instance ("observation-constant") is not
        vv = {str(v).lower() for v in varying_values}
        from .dialect import extract_literals
        memo = sorted({lit.value for lit in extract_literals(code, name)
                       if lit.context not in ("message",) and lit.value.lower() in vv} |
                      {x["value"] for x in lits if x.get("cls") == "observation"})
        checks.append(Check("literals", not memo, "hold",
                            f"literal(s) that are instance data (vary across instances) {memo}: make them "
                            "parameters or read them at run time" if memo else ""))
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
