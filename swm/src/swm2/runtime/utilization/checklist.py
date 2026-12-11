"""Action-conditioned entry retrieval.

Before each action the executor is about to take, check whether the knowledge repository contains
entries that mention that action name or target.  Entries that match are "precondition checklist"
items the executor should have consulted.

This is used by the utilization plugin to decide which entries are *applicable* to an action
(``mark_applicable``) and to surface any that were available but not followed.
"""
from __future__ import annotations

import re
from typing import Any

_SPLIT_RE = re.compile(r"[\W_]+")  # tokeniser: non-word characters and underscores


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _SPLIT_RE.split(text) if len(t) >= 3}


def _score(entry: Any, action_tokens: set[str], target_tokens: set[str]) -> float:
    """Relevance score: fraction of action+target tokens that appear in the entry's search text."""
    query = action_tokens | target_tokens
    if not query:
        return 0.0
    text_tokens = _tokens(getattr(entry, "search_text", lambda: "")())
    hit = query & text_tokens
    # weight action token hits slightly higher than target token hits
    action_hit = hit & action_tokens
    target_hit = hit & target_tokens
    score = (len(action_hit) * 1.5 + len(target_hit)) / (len(action_tokens) * 1.5 + len(target_tokens) + 1e-9)
    return round(score, 4)


def action_conditioned_entries(repo: Any, action: str, target: str, scope: str) -> list[Any]:
    """Return entries from ``repo`` that mention ``action`` or ``target``, ranked by relevance.

    Parameters
    ----------
    repo:
        A ``swm2.knowledge.Repository`` (or anything with a ``.view`` attribute that has a
        ``recall(scope, k=...)`` and ``peek(id)`` interface).
    action:
        The primitive action name the executor is about to execute (e.g. ``"click"``, ``"put"``).
    target:
        The main argument target (e.g. a key name, a URL path, an element label). May be empty.
    scope:
        The current task scope (``domain/job`` path).

    Returns a list of ``Entry`` objects ordered by descending relevance score.  Entries with score
    zero are excluded.  At most 20 entries are returned.
    """
    view = repo.view if hasattr(repo, "view") else repo
    action_tokens = _tokens(action)
    target_tokens = _tokens(target)
    if not action_tokens and not target_tokens:
        return []
    # Pull up to 200 candidates from the scope, then rank by relevance
    candidates = view.recall(scope, k=200)
    scored: list[tuple[float, Any]] = []
    seen: set[str] = set()
    for hit in candidates:
        if hit.id in seen:
            continue
        seen.add(hit.id)
        entry = view.peek(hit.id)
        if entry is None:
            continue
        s = _score(entry, action_tokens, target_tokens)
        if s > 0:
            scored.append((s, entry))
    scored.sort(key=lambda x: -x[0])
    return [entry for _, entry in scored[:20]]
