"""Glue between the port and the UNCHANGED admission ladder.

* ``ladder``: sends a record through ``admission.admit`` with L2 cases built ONLY from natural evidence
  (``SkillsKit.l2_cases`` over the natural store, then ``evidence.check_l2_cases``). The traces and varying values
  are chosen exactly as ``SkillsKit.admit`` chooses them.
* Lifting an ``admitted_L1`` skill when new natural instances arrive: ``admission.lift_l2`` (the skills team's hook,
  replacing this module's former ``_ReadmitView`` workaround) re-runs the unchanged ladder -- S, L1, the contract /
  parameter / read-back rules, every stored and new L2 case, ``L2_MIN_INSTANCES`` -- on the admitted record. A lift
  whose S / L1 / rules fail stores nothing (``lift="blocked: ..."``); otherwise the L2 outcome is stored as ``admit``
  stores it (``lift="re-validated"``). The thresholds and what counts as L2 evidence are untouched.
* ``propose_synthesized``: what ``SkillsKit.synthesize`` does after its synthesis call (version, replay-argument
  grounding, the L1 case, propose), for a ``SynthesisResult`` from another synthesizer (SkillWeaver's).
"""
from __future__ import annotations

from typing import Any

from ..admission import Validator, admit, l1_case, lift_l2
from ..capture import Trace
from ..discovery import EffectUnit
from ..generalize import ground_args
from ..record import SkillRecord
from ..synthesis import SynthesisResult
from .evidence import ClassedStore, check_l2_cases


def admit_inputs(kit: Any, rec: SkillRecord) -> tuple[list[Trace], set[str]]:
    """The traces and varying values ``SkillsKit.admit`` would pass to ``admit`` (copied logic)."""
    unit_id = kit.unit_of.get(rec.name) or rec.meta.get("unit")
    if unit_id and str(unit_id).startswith("seq:"):
        occ = kit.occurrence(unit_id)
        traces = [kit.traces.get(occ[0].trace_id)]
        others = [o[0].trace_id for o in kit.occurrences([u.key for u in occ])]
    else:
        traces = [kit.traces.get(kit.unit(unit_id).trace_id)] if unit_id else []
        others = [u.trace_id for u in kit.same_key(kit.unit(unit_id).key)] if unit_id else []
    varying, n_inst = kit.varying(rec)
    if n_inst > 1 and traces:
        traces += [kit.traces.get(t) for t in dict.fromkeys(others) if t != traces[0].trace_id]
    return traces, varying


def ladder(library: Any, kit: Any, rec: SkillRecord, validator: Validator, *, natural: ClassedStore,
           natural_instances: set[str], mode: str = "swm2") -> dict[str, Any]:
    """Admit a candidate, or lift an ``admitted_L1`` record, on natural evidence only."""
    if rec.status not in ("candidate", "admitted_L1"):
        return {"ok": False, "record_id": rec.record_id, "status": rec.status, "error": "not candidate / admitted_L1"}
    l2 = check_l2_cases(kit.l2_cases(rec), natural, natural_instances=natural_instances)
    if rec.status == "admitted_L1":
        have = {c.case_id for c in rec.regression_cases}
        if not [c for c in l2 if c.case_id not in have]:
            return {"ok": False, "record_id": rec.record_id, "status": rec.status, "lift": "no new natural L2 case"}
    traces, varying = admit_inputs(kit, rec)
    if rec.status == "admitted_L1":
        res = lift_l2(library, rec, validator, l2, traces=traces, mode=getattr(kit, "mode", mode),
                      varying_values=varying)
    else:
        res = admit(library, rec, validator, traces=traces, mode=getattr(kit, "mode", mode), l2_cases=l2,
                    varying_values=varying)
    return {"ok": True, **res.summary(), "l2_cases": [c.case_id for c in l2]}


def propose_synthesized(kit: Any, res: SynthesisResult, unit: EffectUnit, trace: Trace) -> dict[str, Any]:
    """``SkillsKit.synthesize``'s post-processing for a synthesis result from another synthesizer."""
    if res.status != "ok" or res.record is None:
        kit.synth_failures.append({"unit": unit.unit_id, "error": res.error, "calls": res.call_ids})
        return {"ok": False, "unit": unit.unit_id, "error": res.error, "calls": res.call_ids, "cost": res.cost_usd}
    rec = res.record
    if kit.library.versions(rec.name):
        rec.version = kit.library.next_version(rec.name)
    prov, ungrounded = ground_args(res.replay_args, trace, skill_doc=rec.doc)
    for k, v in res.arg_provenance.items():
        if k in prov:
            prov[k] = f"{prov[k]} (model: {v[:80]})"
    rec.regression_cases.append(l1_case(rec, trace, kit.adapter, res.replay_args, source=f"llm:{res.call_ids[-1]}",
                                        unit_steps=[unit.write_step], require_all=True, arg_provenance=prov))
    if ungrounded:
        rec.meta["case_holds"] = [f"replay args not found in the source trace: {ungrounded}"]
        rec.holds = list(rec.meta["case_holds"])
    rec.meta["replay_args_ungrounded"] = ungrounded
    kit.library.propose(rec)
    kit.unit_of[rec.name] = unit.unit_id
    return {"ok": True, "unit": unit.unit_id, "record_id": rec.record_id, "name": rec.name, "calls": res.call_ids,
            "cost": res.cost_usd, "replay_args": res.replay_args, "ungrounded_args": ungrounded}


__all__ = ["ladder", "admit_inputs", "propose_synthesized"]
