"""Read-only audits over a knowledge repository's journal (used by the acceptance harness and tests).

The repository journals one line per transaction with its ``ops``. Op names are the repository's own
(``swm2.knowledge.repository.Transaction``): ``add``, ``put``, ``edit``, ``confirm``, ``contradict``, ``retire``,
``supersede_old`` / ``supersede_new`` (one supersession writes both), ``drift``, ``link``, ``unlink``. Older harness
code counted an op ``supersede``, which the repository never writes; :data:`LEGACY_SUPERSEDE` is still read so a
journal from any writer is covered.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

SUPERSEDE_NEW = "supersede_new"  # id = the new entry, replaces = the old one
SUPERSEDE_OLD = "supersede_old"  # id = the old entry, by = the new one
LEGACY_SUPERSEDE = "supersede"  # id = old, new = new (never written by swm2.knowledge; kept for old journals)
WRITE_OPS = ("add", "put", SUPERSEDE_NEW)


def _journal(repo_or_journal: Any) -> list[dict[str, Any]]:
    j = repo_or_journal.journal() if hasattr(repo_or_journal, "journal") else repo_or_journal
    return list(j)


def op_counts(repo_or_journal: Any) -> Counter:
    """Op name -> count over the whole journal; ``supersession`` counts supersessions (one per pair of ops)."""
    c: Counter = Counter(op.get("op") for x in _journal(repo_or_journal) for op in x.get("ops", []))
    c["supersession"] = c.get(SUPERSEDE_NEW, 0) + c.get(LEGACY_SUPERSEDE, 0)
    return c


def supersessions(repo_or_journal: Any) -> list[dict[str, Any]]:
    """One record per supersession: old id, new id, author, t, journal line index."""
    out = []
    for n, line in enumerate(_journal(repo_or_journal)):
        for op in line.get("ops", []):
            if op.get("op") == SUPERSEDE_NEW:
                old, new = op.get("replaces"), op.get("id")
            elif op.get("op") == LEGACY_SUPERSEDE:
                old, new = op.get("id"), op.get("new")
            else:
                continue
            out.append({"old": old, "new": new, "author": line.get("author"),
                        "t": op.get("t", line.get("t")), "line": n})
    return out


def authors_by_entry(repo_or_journal: Any, ops: Iterable[str] = WRITE_OPS) -> dict[str, str]:
    """Entry id -> author of the transaction that first wrote it (add, put or supersede_new)."""
    ops = tuple(ops)
    out: dict[str, str] = {}
    for line in _journal(repo_or_journal):
        for op in line.get("ops", []):
            name = op.get("op")
            if name in ops and op.get("id"):
                out.setdefault(op["id"], line.get("author", ""))
            elif name == LEGACY_SUPERSEDE and op.get("new"):
                out.setdefault(op["new"], line.get("author", ""))
    return out


__all__ = ["op_counts", "supersessions", "authors_by_entry", "SUPERSEDE_NEW", "SUPERSEDE_OLD", "LEGACY_SUPERSEDE"]
