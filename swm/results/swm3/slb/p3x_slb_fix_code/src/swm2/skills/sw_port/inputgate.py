"""Input gate on synthesis MATERIAL: only episodes that look correct become skill material (CUAWright
``skill_factory/gate.py``, MIT, commit 35dbcf3: "only correct solves become material", ``gate(result, gold, method)``
with ``gold`` / ``self_verify`` / ``none`` / ``auto``). Ported with our signals:

* ``outcome``      -- a learning-stream episode: the protocol's outcome bit (the closest thing we have to upstream's
                      ``gold``; it is the bit the online protocol provides, nothing more);
* ``self_verify``  -- upstream ``_self_verify``: the agent's OWN final report must not admit failure, the episode
                      must have ended on the agent's own final answer (not the turn cap or an error), and the result
                      must be non-empty (at least one successful write by the agent). Costs nothing; still
                      self-grading (a wrong write the agent believed in passes -- upstream's stated limitation);
* ``judge``        -- SkillWeaver synthetic practice: the builder judge's verdict (``practice_judged``);
* ``none``         -- no gate.
* ``auto``         -- ``outcome`` if the trace carries an outcome bit, else ``judge`` for practice, else
                      ``self_verify``.

This gate decides what may be SYNTHESIZED from. It does not touch admission: L1/L2 cases are judged by ``admit``
unchanged, and natural pool traces are L2 references whether or not they pass this gate (what counts as L2 evidence
is not changed).
"""
from __future__ import annotations

import dataclasses
import re
from typing import Any

from ..capture import Trace
from .evidence import PRACTICE, class_of

_FAIL_WORDS = re.compile(r"\b(unable|could not|couldn't|cannot|can't|failed|not possible|impossible|error)\b", re.I)


@dataclasses.dataclass
class GateResult:
    admit: bool
    reason: str
    method: str


def _agent_writes(trace: Trace, adapter: Any) -> int:
    n = 0
    for s in trace.steps:
        if s.ok and not s.source.startswith(("probe", "skill:")):
            try:
                n += bool(adapter.is_write(s.action, s.args))
            except Exception:  # noqa: BLE001
                pass
    return n


def self_verify(trace: Trace, adapter: Any) -> GateResult:
    meta = trace.meta or {}
    if meta.get("stopped") not in (None, "final"):
        return GateResult(False, f"the agent did not finish on its own (stopped: {meta.get('stopped')})",
                          "self_verify")
    final = str(meta.get("final") or "")
    if final and _FAIL_WORDS.search(final):
        return GateResult(False, "the agent's own final report admits failure", "self_verify")
    if _agent_writes(trace, adapter) == 0:
        return GateResult(False, "result is empty (no successful write by the agent)", "self_verify")
    return GateResult(True, "self-verify passed (finished, no failure report, non-empty)", "self_verify")


def material_gate(trace: Trace, adapter: Any, method: str = "auto") -> GateResult:
    if method == "none":
        return GateResult(True, "no gate (admit all)", "none")
    if method == "outcome" or (method == "auto" and "success" in (trace.outcome or {})):
        ok = bool((trace.outcome or {}).get("success"))
        return GateResult(ok, "protocol outcome: success" if ok else "protocol outcome: failure", "outcome")
    if method == "judge" or (method == "auto" and class_of(trace) == PRACTICE):
        j = (trace.meta or {}).get("judge") or {}
        ok = bool(j.get("success"))
        return GateResult(ok, f"practice judge: {'success' if ok else 'failure'}", "judge")
    return self_verify(trace, adapter)


__all__ = ["GateResult", "material_gate", "self_verify"]
