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
    samples: int = 2                    # proposer samples per procedural step
    think_tokens: int = 0               # reasoning budget of a carried step (0: none; the full deliberation's is ~512)
    stop_on_error_text: bool = True     # a page / observation reporting a problem returns control
    block_chars: int = 1400

    @classmethod
    def from_cfg(cls, cfg: Any) -> "ProcConfig":
        sec = dict(cfg.section("proc")) if hasattr(cfg, "section") else {}
        unknown = sorted(set(sec) - set(cls.__dataclass_fields__))
        if unknown:
            raise KeyError(f"unknown keys in the 'proc' config section: {unknown}")
        return cls(**sec)


#: plan framing in CAM's own words (generic English, no site or platform)
_FRAME = re.compile(r"(let me plan|plan:|my plan|the plan|plan is|steps:|next steps|step by step|i will|i'll|"
                    r"here's what|to do:|action plan|execution plan|approach is|approach:|let me do|let me execute|"
                    r"execute:|order:|sequence:)", re.IGNORECASE)
#: action verbs that start an executable step (generic English); a tool name (word.word) is an action too
_VERBS = set("""register create post publish send write build draft open navigate fill click submit sign log verify
check read get list search fetch inspect review look view browse recheck test try run set configure install deploy
enable disable start continue finish gather collect establish re-establish reestablish decide choose pick find use go
visit prepare edit save follow request ask reply respond join invite update add make share upload download reach contact
schedule launch announce email message call wait monitor observe track measure confirm complete close move copy
attach link research study explore compare analyze analyse plan iterate improve fix repair retry solve handle setup
set-up sign-up signup login log-in pin generate design implement code compose summarize summarise note record
commit figure determine identify evaluate assess""".split())
_READ_VERBS = set("""check read get list search fetch inspect review look view browse recheck test monitor observe track
measure research study explore compare analyze analyse gather collect find see re-establish reestablish""".split())
_READ_TOOL = re.compile(r"\b[a-z_]+\.(get|list|read|fetch|search|inspect|status|stats|events|info|view|find)\w*",
                        re.IGNORECASE)


def _lead(item: str) -> str:
    t = re.sub(r"^[\s*_`\-\u2022]+", "", str(item)).strip()
    t = re.sub(r"^(i'll|i will|then|first|next|finally|now|and|also|let me|we'll|we will|to)[,:]?\s+", "", t,
               flags=re.IGNORECASE)
    t = re.sub(r"^(i'll|i will|let me)\s+", "", t, flags=re.IGNORECASE)
    return t


def _is_action(item: str) -> bool:
    t = _lead(item)
    if re.match(r"^[a-z_]+\.[a-z_]+", t):                  # a tool call written as its name
        return True
    w = re.split(r"[\s(:,.;/]+", t.lower(), maxsplit=1)[0] if t else ""
    return w in _VERBS


def _is_read(item: str) -> bool:
    t = _lead(item)
    if _READ_TOOL.match(t):
        return True
    w = re.split(r"[\s(:,.;/]+", t.lower(), maxsplit=1)[0] if t else ""
    return w in _READ_VERBS


def _lists(text: str) -> List[Dict[str, Any]]:
    """Candidate step lists with their position: numbered lists (inline or one per line), bullet lists, and
    "first ... then ... finally" sequences."""
    out: List[Dict[str, Any]] = []
    cur: List[str] = []
    start, expect = 0, 1
    for m in re.finditer(r"(?:^|\s)(\d{1,2})[.)]\s+(.+?)(?=(?:\s\d{1,2}[.)]\s)|\n\s*\n|$)", text, re.DOTALL):
        n = int(m.group(1))
        item = " ".join(m.group(2).split())
        if n == 1:
            if len(cur) >= 2:
                out.append({"items": cur, "pos": start, "kind": "numbered"})
            cur, start, expect = [item], m.start(), 2
        elif n == expect and cur:
            cur.append(item)
            expect += 1
    if len(cur) >= 2:
        out.append({"items": cur, "pos": start, "kind": "numbered"})
    lines = text.split("\n")
    pos, blk, bstart = 0, [], 0
    for ln in lines + [""]:
        if re.match(r"^\s*[-*\u2022]\s+\S", ln):
            if not blk:
                bstart = pos
            blk.append(re.sub(r"^\s*[-*\u2022]\s+", "", ln).strip())
        else:
            if len(blk) >= 2:
                out.append({"items": blk, "pos": bstart, "kind": "bullets"})
            blk = []
        pos += len(ln) + 1
    for para in re.finditer(r"[^\n]+(?:\n[^\n]+)*", text):
        p = para.group(0)
        f = re.search(r"\bfirst\b", p, re.IGNORECASE)
        if not f or not re.search(r"\b(then|next|finally|after that)\b", p[f.start():], re.IGNORECASE):
            continue
        p = p[f.start():]                             # the sequence starts at "first" (positions compare lists)
        parts = [x.strip(" .;") for x in _SEQ.split(p)]
        steps = [parts[k + 1].split(". ")[0].strip(" .;") for k in range(1, len(parts) - 1, 2) if parts[k + 1].strip()]
        if len(steps) >= 2:
            out.append({"items": steps, "pos": para.start() + f.start(), "kind": "sequence"})
    return out


def extract_plan(reasoning: str, max_items: int = 10) -> List[str]:
    """The plan CAM declared in its own reasoning (live review of runs 10-11: the last list was often a read batch
    or a list of considerations). Candidate lists (numbered, bullets, first/then sequences) qualify when at least
    half their items are actions (an action verb or a tool name). A list CAM *frames* as its plan ("let me plan",
    "plan:", "steps:", "I will", "next steps", "the approach is" ...) wins over unframed ones; among equals the
    last. When the chosen plan is followed by a qualifying read-only list (the batch CAM reads first), that batch
    becomes the plan's first step (its leading run of reads, e.g. "first, gather state: ... then register"), so the
    reads are done and execution continues into the plan instead of ending after them. Steps are kept in CAM's words (their first sentence)."""
    text = str(reasoning or "").replace("\r", "")
    cands = []
    for c in _lists(text):
        items = [x for x in c["items"] if x]
        if len(items) < 2 or sum(_is_action(x) for x in items) * 2 < len(items):
            continue
        before = text[max(0, c["pos"] - 60):c["pos"]]          # the words just before the list
        c["framed"] = bool(_FRAME.search(before))
        c["read_only"] = all(_is_read(x) for x in items)
        cands.append(c)
    if not cands:
        return []
    framed = [c for c in cands if c["framed"] and not c["read_only"]]
    if framed:
        plan = max(framed, key=lambda c: c["pos"])
    else:
        acting = [c for c in cands if not c["read_only"]]
        plan = max(acting or cands, key=lambda c: c["pos"])
    steps = [re.split(r"(?<=[.!?])\s+(?=[A-Z])", x)[0] for x in plan["items"]]
    later = [c for c in _lists(text) if c["pos"] > plan["pos"]]
    if later and not plan["read_only"]:
        batch: List[str] = []
        for x in later[-1]["items"]:                 # the reads CAM decided to do first (a leading run of reads)
            if not _is_read(x):
                break
            batch.append(_lead(x))
        if batch:
            steps = ["first the reads CAM decided on: " + "; ".join(batch)[:200]] + steps
    return [_short(x) for x in steps[:max_items]]


def _short(s: str, n: int = 180) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 3] + "..."


_ERR = re.compile(r"(^|[.!:;]\s)[^.!\n]{0,80}\b(error|invalid|must|is required|are required|incorrect|wrong|failed|"
                  r"not allowed|try again|does not match|doesn't match|is taken|already taken|denied|refused|"
                  r"could not|cannot be|unable to)\b[^.!\n]{0,80}", re.IGNORECASE)


def error_text(text: str) -> Optional[str]:
    """A problem the page / observation reports in words (a validation error answered with an ordinary page)."""
    m = _ERR.search(str(text or ""))
    return " ".join(m.group(0).split())[:160] if m else None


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


def step_outcome(result: Any, check_errors: bool = True) -> Dict[str, Any]:
    """What a carried step's result says: ok / stop reason."""
    st = getattr(getattr(result, "status", None), "value", getattr(result, "status", ""))
    fc = getattr(getattr(result, "failure_class", None), "value", getattr(result, "failure_class", None))
    obs = " ".join(str(getattr(o, "text", "")) for o in (getattr(result, "observations", None) or [])[:3])
    hc = human_check(obs) or human_check(getattr(result, "failure_detail", "") or "")
    stop, hard = None, False
    if hc:
        stop, hard = f"human verification requested ('{hc}'): CAM must stop and report it, never bypass it", True
    elif str(st).lower() not in ("ok", "resultstatus.ok"):
        stop = f"the step's result was {st}" + (f" ({fc})" if fc else "")
        hard = "denied" in str(st).lower()
    elif check_errors and error_text(obs):
        stop = f"the page reported a problem: \"{error_text(obs)}\""
    return {"status": str(st), "obs": _short(obs, 160), "stop": stop, "hard": hard}


# ================================================================================================ subgoal focus (SG)
# Subgoal-focused execution (live session's proposal, 2026-12-03; the operator's wording: "CAM chooses an intermediate
# objective and can then carry out a coherent sequence ... without invoking its entire high-level reasoning"). After a
# fully deliberated decision, the intermediate objective CAM states in its own reasoning becomes a temporary focused
# task: the following decisions keep CAM's normal (short) reasoning but read a focused context - the subgoal as the
# objective text, the steps done and observations since it was set, the tool list, the identity / resource lines; no
# carried notes, no earlier history, no data blocks. Control returns to the full context when CAM writes SUBGOAL_DONE
# or SUBGOAL_ABANDON, on a failed / denied step, a human-verification request, a page reporting a problem, a step or
# age bound, a new objective or a strategic switch. Selection and authorization are unchanged (LCL's values keep the
# full objective); nothing is site-specific.

@dataclass
class SGConfig:
    enabled: bool = False
    max_steps: int = 10                 # focused decisions before the full context returns
    max_decisions: int = 14
    stop_on_error_text: bool = True
    persist: bool = False               # the focus lasts until CAM writes SUBGOAL_DONE / SUBGOAL_ABANDON or a hard stop
                                        # (denied step, human verification, new objective, strategic switch); failed
                                        # steps and pages reporting a problem stay inside the focus for CAM to repair
    persist_max_steps: int = 40         # safety bounds of a persistent focus
    persist_max_decisions: int = 60
    keep_blocks: str = "operator"       # digest blocks kept in the focused context (comma-separated): the operator's
                                        # messages carry resources (addresses, credential names), not history

    @classmethod
    def from_cfg(cls, cfg: Any) -> "SGConfig":
        sec = dict(cfg.section("sg")) if hasattr(cfg, "section") else {}
        unknown = sorted(set(sec) - set(cls.__dataclass_fields__))
        if unknown:
            raise KeyError(f"unknown keys in the 'sg' config section: {unknown}")
        return cls(**sec)


_NOW = re.compile(r"(?:^|[.!\n]\s*)(?:so\s+)?(?:now|next|right now|first)[,:]?\s+(?:i(?:'ll| will| need to| should)|"
                  r"let me|let's|we(?:'ll| will))\s+([^.!\n]{6,180})", re.IGNORECASE)


_DELIBERATE = set("""decide commit determine choose pick plan consider figure evaluate assess think reconsider iterate
reflect""".split())


def _executable(step: str) -> bool:
    """An action step that is neither a read nor a deliberation (deciding is what the full context is for)."""
    t = _lead(step)
    w = re.split(r"[\s(:,.;/+]+", t.lower(), maxsplit=1)[0] if t else ""
    return _is_action(step) and not _is_read(step) and w not in _DELIBERATE


def extract_subgoal(reasoning: str) -> Optional[str]:
    """The intermediate objective CAM states in its own reasoning: the first executable step of its declared plan
    (not a read batch, not a deliberation such as "decide the niche"; e.g. "Register an account NOW"); else the last
    "now / next I'll ... / let me ..." executable sentence. None when CAM states none (nothing is invented)."""
    plan = extract_plan(reasoning)
    for st in plan:
        if st.startswith("first the reads"):
            continue
        if _executable(st):
            return _short(st, 180)
    hits = [m.group(1).strip() for m in _NOW.finditer(str(reasoning or ""))]
    hits = [h for h in hits if _executable(h)]
    return _short(hits[-1], 180) if hits else None


@dataclass
class Subgoal:
    text: str
    declared_at: int
    start_ts: float
    objective: str = ""
    strategy: Optional[str] = None
    done: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"text": self.text, "declared_at": self.declared_at, "start_ts": self.start_ts,
                "objective": self.objective, "strategy": self.strategy, "done": list(self.done[-12:])}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Subgoal":
        return cls(str(d.get("text", "")), int(d.get("declared_at", 0)), float(d.get("start_ts", 0.0)),
                   str(d.get("objective", "")), d.get("strategy"), list(d.get("done") or []))


def focused_objective(sg: Subgoal, objective: str) -> str:
    first = str(objective or "").strip().split(". ")[0][:240]
    return (f"Your current intermediate objective, which you (CAM) set yourself toward your overall objective "
            f"(\"{first}\"): {sg.text}\nWork on this intermediate objective now, step by step, with the tools "
            f"listed. When it is achieved, write SUBGOAL_DONE in your reasoning; if it turns out to be wrong or "
            f"impossible, write SUBGOAL_ABANDON and say why.")


def subgoal_block(sg: Subgoal) -> str:
    done = "\n".join((f"- {d.get('op')}: {d.get('status')} {d.get('obs', '')}"[:220] +
                      (f" [problem: {d['problem'][:120]}]" if d.get("problem") else "")) for d in sg.done[-8:])
    return (f"steps taken for this intermediate objective so far (decision {sg.declared_at} onward):\n" +
            (done or "- none yet"))


def subgoal_marker(text: str) -> Optional[str]:
    t = str(text or "")
    if "SUBGOAL_DONE" in t:
        return "CAM declared the intermediate objective achieved"
    if "SUBGOAL_ABANDON" in t:
        return "CAM declared the intermediate objective wrong or impossible"
    return None
