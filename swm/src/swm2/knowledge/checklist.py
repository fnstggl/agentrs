"""Checklist briefing prefix for procedural knowledge (P3A recommendation 6).

``checklist_prefix`` selects the top-N entries of kind "rule" or "procedure" from the
entries that would be served in the briefing and renders them as a numbered checklist.
When ``checklist_mode`` is True in ``SWMConfig``, ``KnowledgePlugin.brief`` prepends this
text so the agent sees the most important procedural rules prominently before the rest of
the briefing.

LLM-free, environment-agnostic, deterministic.
"""
from __future__ import annotations

from typing import Sequence

from .schema import Entry

CHECKLIST_KINDS = frozenset(("rule", "procedure"))

# Rough score: confirmed > hypothesis; then net support (n_for - n_against); then id for stability.
def _rank_key(e: Entry) -> tuple[int, int, str]:
    status_rank = 0 if e.status == "confirmed" else 1
    net = -(e.n_for - e.n_against)
    return (status_rank, net, e.id)


def checklist_prefix(entries: Sequence[Entry], max_items: int = 5) -> str:
    """Return a numbered checklist of the top procedural rules/procedures in ``entries``.

    Parameters
    ----------
    entries:
        The full list of entries that will appear in the briefing (any kind; this function
        filters to "rule" and "procedure").
    max_items:
        Maximum number of items in the checklist (default 5).

    Returns
    -------
    str
        A formatted numbered list string, or an empty string when no eligible entries exist.
        The caller prepends this to the briefing text when ``checklist_mode`` is on.
    """
    eligible = [e for e in entries if e.kind in CHECKLIST_KINDS]
    if not eligible:
        return ""
    eligible.sort(key=_rank_key)
    top = eligible[:max_items]
    lines = ["[Procedural checklist -- apply before acting]"]
    for i, e in enumerate(top, 1):
        status_note = "" if e.status == "confirmed" else " (unconfirmed)"
        lines.append(f"{i}. [{e.id}]{status_note} {e.brief}")
    return "\n".join(lines)
