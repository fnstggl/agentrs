"""Glue between the port and the UNCHANGED admission ladder.

* ``ladder``: sends a record through ``admission.admit`` with L2 cases built ONLY from natural evidence
  (``SkillsKit.l2_cases`` over the natural store, then ``evidence.check_l2_cases``). The traces and varying values
  are chosen exactly as ``SkillsKit.admit`` chooses them.
* Lifting an ``admitted_L1`` skill when new natural instances arrive: ``admit`` always moves a record that passes L1
  to ``admitted_L1`` with ``set_status``, and ``admitted_L1 -> admitted_L1`` is not a legal transition, so ``admit``
  cannot be re-run on an admitted record (and ``SkillsKit.admit`` refuses anything but a candidate). Without editing
  ``admission.py`` (owned by the skills team), ``_ReadmitView`` passes the library through and changes exactly two
  things for an ``admitted_L1`` record: the no-op ``admitted_L1 -> admitted_L1`` step is stored as a ``save`` (status
  unchanged), and a ``save`` that would store gate rejections or holds on the ADMITTED record is skipped (the stored
  record stays as it was; the lift is reported as blocked). Every other transition -- in particular
  ``admitted_L1 -> admitted_L2`` -- goes through ``SkillLibrary.set_status`` unchanged, with its provenance and
  hold checks. The thresholds and what counts as L2 evidence are untouched. (Hook requested from the skills team:
  ``admit`` accepting an ``admitted_L1`` record, see archaeology/P2_round3_sw.md.)
* ``propose_synthesized``: what ``SkillsKit.synthesize`` does after its synthesis call (version, replay-argument
  grounding, the L1 case, propose), for a ``SynthesisResult`` from another synthesizer (SkillWeaver's).
"""
from __future__ import annotations

from typing import Any

from ..admission import Validator, admit, l1_case
from ..capture import Trace
from ..discovery import EffectUnit
from ..generalize import ground_args
from ..record import SkillRecord
from ..synthesis import SynthesisResult
from .evidence import ClassedStore, check_l2_cases


class _ReadmitView:
    def __init__(self, library: Any, rec: SkillRecord):
        self._lib = library
        self._rid = rec.record_id
        self.skipped: list[str] = []
        self.saved: list[str] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._lib, name)

    def _stored_status(self, rec: SkillRecord) -> str:
        cur = self._lib.get(rec.name, rec.version)
        return cur.status if cur is not None else ""

    def save(self, rec: SkillRecord, message: str, **kw: Any) -> SkillRecord:
        if rec.record_id == self._rid and self._stored_status(rec) == "admitted_L1" and \
                (rec.holds or not rec.gate.get("passed", True)):
            self.skipped.append(message)
            return rec
        self.saved.append(message)
        return self._lib.save(rec, message, **kw)

    def set_status(self, rec: SkillRecord, new: str, reason: str, **kw: Any) -> SkillRecord:
        if rec.record_id == self._rid and new == "admitted_L1" and self._stored_status(rec) == "admitted_L1":
            return self.save(rec, f"skill {rec.record_id}: re-validated at admitted_L1 ({reason[:120]}) [sw_port]")
        return self._lib.set_status(rec, new, reason, **kw)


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
    view = _ReadmitView(library, rec) if rec.status == "admitted_L1" else library
    res = admit(view, rec, validator, traces=traces, mode=getattr(kit, "mode", mode), l2_cases=l2,
                varying_values=varying)
    out = {"ok": True, **res.summary(), "l2_cases": [c.case_id for c in l2]}
    if isinstance(view, _ReadmitView):
        out["lift"] = "blocked: " + "; ".join(view.skipped)[:300] if view.skipped else "re-validated"
    return out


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
