from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from swm2.knowledge import Entry, Repository, Scope  # noqa: E402


def rule(id_: str, brief: str, paths=(), **kw) -> Entry:
    scope = kw.pop("scope", None) or Scope(paths=list(paths), excludes=kw.pop("excludes", []),
                                           where=kw.pop("where", {}), when=kw.pop("when", ""))
    return Entry(id=id_, kind=kw.pop("kind", "rule"), brief=brief, scope=scope, **kw)


@pytest.fixture
def repo(tmp_path) -> Repository:
    return Repository.init(tmp_path / "kr")


@pytest.fixture
def small_repo(tmp_path) -> Repository:
    r = Repository.init(tmp_path / "kr")
    with r.transaction("seed", t=10) as tx:
        tx.add(rule("r-refund-card", "Refunds go to the original card", ["retail/returns"],
                    excludes=["retail/returns/exchange"], derived_from=["e17"], body="Seen in e17 and e41."))
        tx.add(rule("r-exchange", "Exchanges need the receipt", ["retail/returns/exchange"], derived_from=["e20"]))
        tx.add(rule("r-loan-cap", "Personal loan limit is 5000 USD", ["banking/loans"], derived_from=["e3"],
                    status="confirmed", evidence_for=["e3"]))
        tx.add(rule("r-global-id", "Always verify identity before account changes", [], derived_from=["e1"]))
        tx.add(rule("f-overseas", "Overseas jewelry purchases need the fraud desk", ["banking/cards"],
                    kind="fact", where={"category": "jewelry", "region": "overseas"}, derived_from=["e9"]))
    return r
