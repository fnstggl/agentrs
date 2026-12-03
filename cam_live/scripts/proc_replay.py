"""Replay of plan capture (cam_live.procedure.extract_plan) on CAM's real reasoning (docs/MULTISCALE2.md 5b): what
the procedure mechanism would carry, before (first version, 56f8431a6) and after the live review's fix.

    python proc_replay.py DECISIONS.jsonl [...] [--json OUT]

Categories of an extracted plan: none; read batch (every step a read); not actions (fewer than half the steps are
actions - considerations or options; the fixed extractor rejects these); plan with an outward step (and the index
of its first one); plan without an outward step.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cam_live.procedure import (_SEQ, _is_action, _is_read, _lead, _short, extract_plan,  # noqa: E402
                                extract_subgoal)

OUTWARD = set("""register post publish send submit reply invite join sign signup sign-up email message announce upload
share launch deploy pin""".split())


def extract_plan_v1(reasoning: str, max_items: int = 10) -> List[str]:
    """The first version (56f8431a6): the last numbered list, else first/then segments of the last paragraph."""
    text = str(reasoning or "")
    flat = " ".join(ln.strip() for ln in text.replace("\r", "").split("\n"))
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
    if best:
        return [_short(re.split(r"(?<=[.!?])\s+(?=[A-Z])", s)[0]) for s in best[:max_items]]
    paras = [p for p in re.split(r"\n\s*\n", text) if _SEQ.search(p)]
    if not paras:
        return []
    parts = [p.strip(" .;") for p in _SEQ.split(paras[-1])]
    steps = [parts[i + 1].split(". ")[0].strip(" .;") for i in range(1, len(parts) - 1, 2) if parts[i + 1].strip()]
    return [_short(s) for s in steps[:max_items]] if len(steps) >= 2 else []


def outward(step: str) -> bool:
    t = _lead(step).lower()
    if t.startswith("first the reads"):
        return False
    w = re.split(r"[\s(:,.;/]+", t, maxsplit=1)[0] if t else ""
    if w in ("create", "set", "open", "make") and re.search(r"\baccount|\bprofile\b", t):
        return True                                  # creating an account is an outward step
    return w in OUTWARD or bool(re.match(r"^[a-z_]+\.(send|post|publish|create|register|submit|reply)", t))


def category(plan: List[str]) -> Dict[str, Any]:
    if not plan:
        return {"cat": "none"}
    if sum(_is_action(x) for x in plan) * 2 < len(plan):
        return {"cat": "not_actions"}
    steps = [x for x in plan if not x.startswith("first the reads")]
    if steps and all(_is_read(x) for x in steps):
        return {"cat": "read_batch"}
    first_out = next((i for i, x in enumerate(plan) if outward(x)), None)
    if first_out is not None:
        return {"cat": "plan_outward", "first_outward": first_out, "batch_first": plan[0].startswith("first the reads")}
    return {"cat": "plan_no_outward"}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    texts = []
    tools: set = set()
    for p in a.paths:
        for ln in open(p):
            try:
                d = json.loads(ln)
            except ValueError:
                continue
            data = d.get("data") or {}
            dec = data.get("decision") or data
            gen = (dec.get("diagnostics") or {}).get("generation") or {}
            tools.update(gen.get("prompt_tools") or [])
            th = gen.get("thinking") or []
            if th:
                texts.append(str(th[0]))
    rep: Dict[str, Any] = {"n": len(texts)}
    for name, fn in (("v1", extract_plan_v1), ("v2", extract_plan)):
        cats: Dict[str, int] = {}
        firsts = []
        for t in texts:
            c = category(fn(t))
            cats[c["cat"]] = cats.get(c["cat"], 0) + 1
            if c["cat"] == "plan_outward":
                firsts.append(c["first_outward"])
        rep[name] = {"categories": cats, "share": {k: round(v / max(1, len(texts)), 3) for k, v in cats.items()},
                     "first_outward_step_index": {"mean": round(sum(firsts) / len(firsts), 2) if firsts else None,
                                                  "at_0_or_1": sum(1 for x in firsts if x <= 1)}}
        print(name, rep[name])
    # SG: the intermediate objective CAM states in its own reasoning (what subgoal-focused execution would pursue)
    kinds: Dict[str, int] = {}
    examples: Dict[str, List[str]] = {}
    for t in texts:
        g = extract_subgoal(t)
        k = "none" if not g else ("outward" if outward(g) else ("read" if _is_read(g) else "internal"))
        kinds[k] = kinds.get(k, 0) + 1
        if g and len(examples.setdefault(k, [])) < 8:
            examples[k].append(g)
    # subgoals resting on an obsolete belief: asking to enable / request / get permission for a capability that is
    # among the tools CAM was offered in that run (e.g. "enable get_member_events" while it is listed)
    obs_re = re.compile(r"\b(enable|request|ask for|get permission|permission|access to|unlock|grant)\b", re.I)
    short = {t.split(".", 1)[-1]: t for t in tools}
    obsolete = []
    for t in texts:
        g = extract_subgoal(t)
        if g and obs_re.search(g) and any(len(k) > 5 and k in g for k in short):
            obsolete.append(g)
    rep["obsolete_subgoals"] = {"n": len(obsolete), "share_of_decisions": round(len(obsolete) / max(1, len(texts)), 3),
                                "examples": obsolete[:8]}
    print("obsolete-belief subgoals", rep["obsolete_subgoals"]["n"], "of", len(texts), [x[:80] for x in obsolete[:4]])
    rep["subgoal"] = {"kinds": kinds, "share": {k: round(v / max(1, len(texts)), 3) for k, v in kinds.items()},
                      "examples": examples}
    print("subgoal", rep["subgoal"]["share"])
    for k, v in examples.items():
        print("  ", k, [x[:70] for x in v[:5]])
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
