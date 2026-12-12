"""Stages 9 and 12: select and route (diagnosis §4.2, §4.4; ARCHITECTURE_V2 §6.7 as amended in §4.5.5).

* ``select(library, query)``: retrieval over the admitted skills' catalogue lines (knowledge-repository search);
  candidates, suspects and retired versions are never returned.
* ``route(rec)``: skip / advise / execute from the evidence level alone (``record.route_for``): admitted_L1 ->
  advise (shown as a suggestion, never a tool); admitted_L2 -> execute, except a skill with a write that can only be
  checked by request equivalence, which stays advise until L3 use evidence makes it trusted; trusted -> execute.
* ``pre_holds(...)``: applicability on the CURRENT observable state, by a dry run: the skill runs with a read-only
  broker (its reads are executed through the agent's action interface, its first write is stopped and never
  executed). ``require`` failing before that write means the skill does not apply here; reaching the write (or
  finishing, for a read-only skill) means its preconditions hold. An execute route whose ``pre`` fails is downgraded
  to advise for this use.

The routing table follows CUAWright's route.py idea (route by verified evidence, not by similarity alone; MIT, see
NOTICE).
"""
from __future__ import annotations

import dataclasses
from typing import Any, Callable

from swm2.sandbox.skills import SkillLimits

from .record import SkillRecord, route_for
from .sandbox_exec import EffectBroker, run_sandboxed
from .signature import ArgumentError, Signature, coerce_args


@dataclasses.dataclass
class RouteDecision:
    name: str
    version: int
    route: str                    # skip | advise | execute
    level: str
    reasons: list[str]


def route(rec: SkillRecord, *, pre: bool | None = None) -> RouteDecision:
    base = route_for(rec)
    reasons = [f"evidence level {rec.status}"]
    if base == "advise" and rec.status == "admitted_L2":
        reasons.append("a write can only be checked by request equivalence: advise until L3 use evidence")
    if base == "execute" and pre is False:
        base = "advise"
        reasons.append("preconditions do not hold on the current state")
    return RouteDecision(rec.name, rec.version, base, rec.status, reasons)


def select(library: Any, query: str, k: int = 5) -> list[SkillRecord]:
    return library.search(query, k)


@dataclasses.dataclass
class PreCheck:
    holds: bool
    reached_write: bool
    reason: str
    reads: int


def pre_holds(rec: SkillRecord, sources: dict[str, str], args: dict[str, Any], adapter: Any,
              execute: Callable[[str, dict], "tuple[bool, Any]"], *, limits: SkillLimits | None = None,
              max_actions: int = 20, backend: str | None = None,
              log_out: list | None = None) -> PreCheck:
    try:
        a = coerce_args(Signature.from_dict(rec.signature), args) if rec.signature else dict(args)
    except ArgumentError as e:
        return PreCheck(False, False, f"arguments: {e}", 0)
    broker = EffectBroker(execute, [e.key for e in rec.effects], key_fn=adapter.action_key, is_write=adapter.is_write,
                          max_actions=max_actions, dry_run=True)
    run = run_sandboxed(sources, rec.name, a, broker, limits=limits or SkillLimits(wall_s=20, cpu_s=5),
                        backend=backend)
    reads = sum(1 for x in broker.log if x["verdict"] == "executed")
    if log_out is not None:                  # SWM3: the dry run's reads are observations the contract check reuses
        log_out.extend(broker.log)
    if broker.reached_write:
        return PreCheck(True, True, "reached its first write with every require() satisfied", reads)
    if run.ok:
        return PreCheck(True, False, "read-only skill completed", reads)
    return PreCheck(False, False, f"{run.error_type}: {run.error[:200]}", reads)


__all__ = ["RouteDecision", "route", "select", "PreCheck", "pre_holds"]
