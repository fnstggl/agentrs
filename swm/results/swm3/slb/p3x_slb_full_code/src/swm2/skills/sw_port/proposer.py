"""An LLM ``ArgProposer`` (``admission.ArgProposer`` protocol): CUAWright's strict slot filling and template-gap
check, ported (``skill_factory/fill.py`` ``fill_params`` and ``decide.py`` ``template_gap``; MIT, commit 35dbcf3).

We had only ``FixtureArgProposer`` (analyst tables). This one fills a skill's parameters from what an agent can see
on a NATURAL development instance -- its task text -- and DECLINES (raises) rather than guess:

* gap check first (``GAP_SYSTEM``): does running the skill faithfully answer this task, or would it silently drop or
  change a requirement? A non-empty ``unmet`` declines. Our skills have no template sentence; the skill's name,
  parameters and doc stand in for it (declared adaptation);
* then strict filling (``FILL_SYSTEM``): every parameter the task does not state comes back null -> decline
  ("won't guess"), exactly as CUAWright's ``promote``.

The resulting L2 case is built by the unchanged ``admission.l2_case_from_proposer`` and judged by ``admit``. Both
calls are logged builder calls (purposes ``sw_gap`` / ``sw_fill``).
"""
from __future__ import annotations

from typing import Any

from swm.llm import extract_json

from ..llmlog import LLMCallLog
from ..record import SkillRecord
from ..synthesis import call_logged
from . import prompts as P


def _json(text: str) -> dict[str, Any] | None:
    try:
        d = extract_json(text)
    except ValueError:
        return None
    return d if isinstance(d, dict) else None


def param_names(rec: SkillRecord) -> list[str]:
    sig = rec.signature or {}
    if not sig.get("params"):
        try:
            from ..signature import signature_from_source
            sig = signature_from_source(rec.code, rec.name, require_annotations=False).to_dict()
        except Exception:  # noqa: BLE001
            return []
    return [p["name"] for p in sig.get("params") or []]


class FillArgProposer:
    label = "proposer:sw_fill"

    def __init__(self, llm: Any, log: LLMCallLog, *, learner_run: str, gap_check: bool = True,
                 budget: int = 2000, retry_budget: int = 4000):
        self.llm, self.log, self.learner_run = llm, log, learner_run
        self.gap_check = gap_check
        self.budget, self.retry_budget = budget, retry_budget
        self.calls: list[str] = []

    def _call(self, system: str, user: str, purpose: str, meta: dict[str, Any]) -> tuple[dict[str, Any], str]:
        status, d, ids, _c, err = call_logged(self.llm, self.log, [{"role": "system", "content": system},
                                                                   {"role": "user", "content": user}],
                                              purpose=purpose, learner_run=self.learner_run, budget=self.budget,
                                              retry_budget=self.retry_budget, meta=meta, parse=_json)
        self.calls += ids
        if status != "ok" or d is None:
            raise RuntimeError(f"{purpose} call failed: {err}")
        return d, ids[-1]

    def propose(self, rec: SkillRecord, instance_ref: str, instruction: str
                ) -> tuple[dict[str, Any], dict[str, str], str]:
        names = param_names(rec)
        if not names:
            raise ValueError(f"{rec.name}: no parameters to fill")
        meta = {"skill": rec.record_id, "instance": instance_ref}
        if self.gap_check:
            template = f"{rec.name}({', '.join(names)}): {' '.join((rec.doc or '').split())[:600]}"
            d, _cid = self._call(P.GAP_SYSTEM, P.gap_user(instruction, template), "sw_gap", meta)
            gap = str(d.get("unmet") or "").strip()
            if gap:
                raise ValueError(f"task needs something the skill can't express: {gap}")
        examples = [c.args for c in rec.regression_cases if c.level == "L1"]
        d, cid = self._call(P.FILL_SYSTEM, P.fill_user(instruction, names, examples), "sw_fill", meta)
        got = d.get("params") if isinstance(d.get("params"), dict) else {}
        params = {p: (got.get(p) if got.get(p) not in ("", "null", "None") else None) for p in names}
        missing = [p for p, v in params.items() if v is None]
        if missing:
            raise ValueError(f"task does not state: {', '.join(missing)} -- won't guess")
        prov = {k: f"filled from the task text ({cid})" for k in params}
        return params, prov, f"{self.label}:{cid}"


__all__ = ["FillArgProposer", "param_names"]
