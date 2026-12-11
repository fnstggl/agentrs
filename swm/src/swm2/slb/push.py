"""Push-only briefing for the comparable SLB condition (ARCHITECTURE_V2 §4, "SLB block protocol").

The official SLB ``Method`` interface offers only ``context(task, phase, window) -> str``: text appended to the
acting agent's system prompt. hermit's pull tool ``wm(name, args)`` is an extra tool channel that leaderboard methods
do not have, so the comparable v2 condition is **push-only**: the executor gets ``repo.package(...)`` and nothing
else. Concretely:

* the package is built with ``include_reach=False`` (no "Reaching the knowledge repository" section, no tool
  description);
* the two lines ``swm2.knowledge.serving.build_package`` always writes for its pull channel -- the catalog overflow
  line "(+N more entries in this scope -- still readable by id, findable via wm search)" and the briefing seam
  "[briefing cut to fit the budget -- wm recall/read for more]" -- are rewritten without the pull hint (both
  replacements are shorter, so the token bound still holds);
* an empty repository (no briefing, no open question, no catalog line) yields ``""``, as v1's renderer does;
* the result is checked: it never mentions the ``wm`` tool, and it is never longer than the budget.

Budget (pre-registered, ``results/p2_slb/PREREG_slb_v2.md``): equal to v1's rendered memory budget, i.e. the largest
context v1 SWM injected (``context_tokens`` in its ``learning_log.jsonl``, same ~4-chars-per-token counter) in the
equal-learner-budget runs of the same scenario. v1 had no explicit cap; this is the most it ever used.
"""
from __future__ import annotations

import re
from typing import Any

from swm2.knowledge.schema import approx_tokens
from swm2.knowledge.serving import BRIEF_SEAM

# max context_tokens over v1 SWM's equal-budget runs (results/slb/slb_b{1,2}eq_swm_s{0,1,2}/memory/learning_log.jsonl;
# verified by tests/swm2/slb/test_slb_budget.py against those logs when they are present)
V1_EQ_RUNS = {"banking_l1": ("slb_b1eq_swm_s0", "slb_b1eq_swm_s1", "slb_b1eq_swm_s2"),
              "banking_l2": ("slb_b2eq_swm_s0", "slb_b2eq_swm_s1", "slb_b2eq_swm_s2")}
V1_MAX_CONTEXT_TOKENS = {"banking_l1": 1939, "banking_l2": 2497}
V1_FALLBACK_TOKENS = max(V1_MAX_CONTEXT_TOKENS.values())  # retail_l1: no equal-budget v1 run exists

_OVERFLOW_RE = re.compile(r"\(\+(\d+) more entries in this scope -- still readable by id, findable via wm search\)")
_SEAM_PUSH = "\n[briefing cut to fit the budget]"
EMPTY_MARKERS = ("(no curated briefing for this scope)", "(none)", "(empty)")


def v1_budget(scenario: str) -> int:
    return V1_MAX_CONTEXT_TOKENS.get(scenario, V1_FALLBACK_TOKENS)


def v1_budget_from_logs(results_slb: Any, scenario: str) -> int | None:
    """Recompute the budget from v1's logs (None if they are not on disk)."""
    import json
    from pathlib import Path
    vals = []
    for run in V1_EQ_RUNS.get(scenario, ()):
        p = Path(results_slb) / run / "memory" / "learning_log.jsonl"
        if not p.exists():
            return None
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if isinstance(r.get("block"), int):
                vals.append(int(r.get("context_tokens") or 0))
    return max(vals) if vals else None


def push_only(text: str) -> str:
    text = _OVERFLOW_RE.sub(lambda m: f"(+{m.group(1)} more entries not shown)", text)
    return text.replace(BRIEF_SEAM, _SEAM_PUSH)


def is_empty(pkg: Any) -> bool:
    return not pkg.catalog_ids and not pkg.question_ids and not pkg.briefing_scopes


def briefing(view: Any, *, instruction: str, scope: str, budget_tokens: int, now_t: int | None) -> tuple[str, Any]:
    """(text, package) for one task. ``instruction`` should already have its timestamp line stripped."""
    pkg = view.package(task=instruction[:2000], scope=scope, budget_tokens=budget_tokens, now_t=now_t,
                       include_reach=False)
    if is_empty(pkg):
        return "", pkg
    text = push_only(pkg.text)
    if approx_tokens(text) > budget_tokens:  # cannot happen (replacements only shorten); checked, not assumed
        raise AssertionError(f"push briefing over budget: {approx_tokens(text)} > {budget_tokens}")
    if mentions_pull(text):
        raise AssertionError("push briefing still carries a pull-channel line")
    return text, pkg


PULL_PHRASES = ("findable via wm search", "wm recall/read for more", "=== Reaching the knowledge repository ===",
                "One tool, wm(name, args)")


def mentions_pull(text: str) -> bool:
    """Does the text carry any line the package writes for the pull channel? (Entry briefs are learner-written
    content and are not inspected here.)"""
    return any(p in text for p in PULL_PHRASES)
