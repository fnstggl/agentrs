"""Test fixtures in a knowledge repository (round 2: criterion H's distractor entries).

A fixture is content the harness puts into a repository to test it (H: thousands of synthetic distractor entries
that stand in for a grown repository). It is not a learner write. It must not pass through the learner write
path (``learner/tools.py``), and under an enforced write policy (``repo.json "write_policy": "enforce"``) the
repository's own transaction check would refuse it: the synthetic entries are ``confirmed`` with one synthetic
episode of support, and some briefs name synthetic episode ids.

``fixture_transaction`` opens an ordinary repository transaction whose git author must be of class ``fixture``
(``fixture:H``). For that one transaction only, the enforced policy is suspended in memory: ``repo.json`` on disk
is not changed, and every other check of ``Transaction.validate`` still applies. The entries keep their generated
statuses. ``authorship_report`` counts the class ``fixture`` on its own: it is neither human content
(``HUMAN_CLASSES``) nor learner content (``learner``).

Gap (listed for the knowledge layer): ``swm2.knowledge`` has no sanctioned way to insert test fixtures under an
enforced policy; this adapter mutates ``Repository.config`` in memory for the duration of the transaction.
"""
from __future__ import annotations

import contextlib
from typing import Any, Iterator

from swm2.knowledge.gitstore import author_class, canonical_author

FIXTURE_CLASS = "fixture"


@contextlib.contextmanager
def fixture_transaction(repo: Any, message: str, *, author: str, t: int | None = None) -> Iterator[Any]:
    """``with fixture_transaction(repo, msg, author="fixture:H") as tx: tx.add(...)``. Commits on normal exit."""
    if author_class(canonical_author(author)) != FIXTURE_CLASS:
        raise ValueError(f"a fixture transaction needs an author of class {FIXTURE_CLASS!r} "
                         f"(e.g. 'fixture:H'), not {author!r}")
    had = "write_policy" in repo.config
    saved = repo.config.get("write_policy")
    repo.config["write_policy"] = "off"
    try:
        with repo.transaction(message, t=t, author=author) as tx:
            yield tx
    finally:
        if had:
            repo.config["write_policy"] = saved
        else:
            repo.config.pop("write_policy", None)


__all__ = ["FIXTURE_CLASS", "fixture_transaction"]
