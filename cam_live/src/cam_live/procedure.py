"""cam_live.procedure — persistent procedural state: CAM's own declared plan carried forward and executed as bounded,
observation-checked steps without full re-deliberation (operator directive 2026-12-03 section 5 and the live
session's evidence of runs 8-11: CAM states its plan and next step, then re-derives everything at the next decision
and defers the step again; one primitive action costs 3.5-7 min of full 9B deliberation). docs/MULTISCALE2.md.

Mechanism (configuration section ``proc``; off unless ``proc.enabled``):

* **Capture.** After a decision taken with full deliberation, the reasoning behind the executed action (the chosen
  sample's own thinking) is read for a plan CAM declared itself: a numbered list, or "first ... then ... finally"
  steps, with at least ``min_steps`` steps. It becomes the active procedure, together with the executed action.
  Nothing is invented: no plan in CAM's own words, no procedure.
* **Execute.** While a procedure is active, the next decision does not deliberate from scratch: the proposer is
  called with thinking off (one short decode) and a digest block that states the procedure, the steps done since it
  was declared with their results, and that it should now execute the next unfinished step with one tool call. The
  candidates still go through CAM's selection (LCL, propensities) and the authorization layer: the strategy stays
  CAM's; this only removes the re-derivation before each primitive step.
* **Check and return control.** After each executed step: a failed or denied result, a failure class, a human-
  verification request in the observation (CAM must stop and report those, never bypass them), no valid step
  proposed, the plan's step budget (``max_steps``) or age (``max_decisions``) exhausted, a new objective or a strategic
  switch ends the procedure; the next decision deliberates fully, with the end and its reason in the digest.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

HUMAN_CHECK = ("captcha", "verify you are human", "are you a robot", "not a robot", "human verification",
               "security check", "unusual traffic")

_NUM = re.compile(r"^\s*(?:step\s*)?(\d{1,2})[.):]\s+(.+)$", re.IGNORECASE)
_SEQ = re.compile(r"\b(first|then|next|after that|afterwards|finally|lastly)\b[,:]?\s+", re.IGNORECASE)


@dataclass
class ProcConfig:
    enabled: bool = False
    min_steps: int = 2
    max_steps: int = 8                  # steps executed under one declared plan before full deliberation again
    max_decisions: int = 12             # age bound (decisions since the plan was declared)
    samples: int = 2                    # proposer samples per procedural step (thinking off)
    block_chars: int = 1400

    @classmethod
    def from_cfg(cls, cfg: Any) -> "ProcConfig":
        sec = dict(cfg.section("proc")) if hasattr(cfg, "section") else {}
        unknown = sorted(set(sec) - set(cls.__dataclass_fields__))
        if unknown:
            raise KeyError(f"unknown keys in the 'proc' config section: {unknown}")
        return cls(**sec)


def extract_plan(reasoning: str, max_items: int = 10) -> List[str]:
    """The plan CAM declared in its own reasoning: the *last* numbered list (1., 2., ... in order) with at least two
    items; else "first X ... then Y ... finally Z" segments of its last paragraph that contains them. Steps are kept
    in CAM's words (shortened)."""
    text = str(reasoning or "")
    lines = [ln.strip() for ln in text.replace("\r", "").split("\n")]
    # numbered lists may also be inline: "1. a 2. b 3. c"
    flat = " ".join(lines)
    best: List[str] = []
    cur: List[str] = []
    expect = 1
    for m in re.finditer(r"(?:^|\s)(\d{1,2})[.)]\s+(.+?)(?=(?:\s\d{1,2}[.)]\s)|$)", flat):
        n = int(m.group(1))
        if n == 1:
            if len(cur) >= 2:
                best = cur
            cur, expect = [m.group(2).strip()], 2
        elif n == expect and cur:
            cur.append(m.group(2).strip())
            expect += 1
    if len(cur) >= 2:
        best = cur
    if best:                                    # a step is its first sentence (the list may run into prose)
        return [_short(re.split(r"(?<=[.!?])\s+(?=[A-Z])", s)[0]) for s in best[:max_items]]
    paras = [p for p in re.split(r"\n\s*\n", text) if _SEQ.search(p)]
    if not paras:
        return []
    parts = [p.strip(" .;") for p in _SEQ.split(paras[-1])]
    steps = []
    for i in range(1, len(parts) - 1, 2):
        s = parts[i + 1].split(". ")[0].strip(" .;")
        if s:
            steps.append(s)
    return [_short(s) for s in steps[:max_items]] if len(steps) >= 2 else []


def _short(s: str, n: int = 180) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 3] + "..."


def human_check(text: str) -> Optional[str]:
    t = str(text or "").lower()
    return next((m for m in HUMAN_CHECK if m in t), None)


@dataclass
class Procedure:
    steps: List[str]
    declared_at: int                       # decision number when CAM declared it
    first_op: str = ""                     # the action executed with the declaration
    done: List[Dict[str, Any]] = field(default_factory=list)
    strategy: Optional[str] = None
    objective: str = ""
    excerpt: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"steps": list(self.steps), "declared_at": self.declared_at, "first_op": self.first_op,
                "done": list(self.done[-12:]), "strategy": self.strategy, "objective": self.objective,
                "excerpt": self.excerpt}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Procedure":
        return cls(list(d.get("steps") or []), int(d.get("declared_at", 0)), str(d.get("first_op", "")),
                   list(d.get("done") or []), d.get("strategy"), str(d.get("objective", "")),
                   str(d.get("excerpt", "")))


def procedure_block(p: Procedure, chars: int = 1400) -> str:
    """The digest block of an active procedure (CAM's own plan, its progress, the instruction to execute)."""
    steps = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(p.steps))
    done = "\n".join(f"- {d.get('op')}: {d.get('status')} {d.get('obs', '')}"[:220] for d in p.done[-6:])
    out = (f"CAM's own plan, declared at its decision {p.declared_at} (do not re-derive it; it stays CAM's plan):\n"
           f"{steps}\nDone since then:\n- {p.first_op}: executed with the declaration\n{done}\n"
           f"Now execute the NEXT unfinished step of this plan with exactly one tool call, using what the latest "
           f"observations show (element references, values). If every step is done, or the page shows something "
           f"unexpected, a failure or a human-verification request, do not continue the plan: say so instead of a "
           f"tool call.")
    return out[:chars]


def ended_block(p: Procedure, reason: str) -> str:
    return (f"CAM's plan declared at decision {p.declared_at} ended after {len(p.done)} carried step(s): {reason}. "
            f"Reconsider the situation from the latest observations.")


def step_outcome(result: Any) -> Dict[str, Any]:
    """What a carried step's result says: ok / stop reason."""
    st = getattr(getattr(result, "status", None), "value", getattr(result, "status", ""))
    fc = getattr(getattr(result, "failure_class", None), "value", getattr(result, "failure_class", None))
    obs = " ".join(str(getattr(o, "text", "")) for o in (getattr(result, "observations", None) or [])[:3])
    hc = human_check(obs) or human_check(getattr(result, "failure_detail", "") or "")
    stop = None
    if str(st).lower() not in ("ok", "resultstatus.ok"):
        stop = f"the step's result was {st}" + (f" ({fc})" if fc else "")
    elif hc:
        stop = f"human verification requested ('{hc}'): CAM must stop and report it, never bypass it"
    return {"status": str(st), "obs": _short(obs, 160), "stop": stop}
