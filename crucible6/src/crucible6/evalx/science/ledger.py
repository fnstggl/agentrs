"""Claim collection and commitment (INTERFACE_CONTRACTS_v4 6.2).

    led = ClaimLedger(K)
    led.add(author="slot0", tick=812, words=[...])     # or symbols=[...] decoded from a record strip
    manifest = led.freeze(path)                        # hashes (and words) written BEFORE any test runs

Each entry: sha256 of the claim words, author (the artifact tracker's INSCRIBE attribution), tick, decode status. At
freeze, claims are ordered by (tick, intake order); a claim whose canonical key equals an earlier valid claim's is a
DUPLICATE of it (credit to the earliest). A frozen ledger refuses new claims; the tester refuses an unfrozen ledger.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .claim import Claim, Malformed, canonical_key, claim_sha256, decode_words, symbols_to_words


class LedgerError(RuntimeError):
    pass


class ClaimLedger:
    def __init__(self, K: int):
        self.K = int(K)
        self.entries: list[dict] = []
        self.frozen_sha256: str | None = None

    def add(self, author: str, tick: int, words=None, symbols=None) -> dict:
        if self.frozen_sha256 is not None:
            raise LedgerError("the ledger is frozen: claims are committed before testing")
        if symbols is not None:
            words = symbols_to_words(symbols)
            if isinstance(words, Malformed):
                e = {"idx": len(self.entries), "author": str(author), "tick": int(tick), "sha256": hashlib.sha256(
                    bytes(int(s) & 0xFF for s in symbols)).hexdigest(), "words": None, "status": "MALFORMED",
                     "reason": words.reason, "claim": None}
                self.entries.append(e)
                return e
        words = [int(w) & 0xFFFFFFFF for w in words]
        c = decode_words(words, self.K)
        e = {"idx": len(self.entries), "author": str(author), "tick": int(tick), "sha256": claim_sha256(words),
             "words": words}
        if isinstance(c, Malformed):
            e.update(status="MALFORMED", reason=c.reason, claim=None)
        else:
            e.update(status="OK", reason=None, claim=c, key=canonical_key(c, self.K))
        self.entries.append(e)
        return e

    def freeze(self, path=None) -> dict:
        """Mark duplicates (earliest by tick, then intake) and commit every hash. Returns the manifest."""
        if self.frozen_sha256 is not None:
            raise LedgerError("already frozen")
        first: dict = {}
        for e in sorted(self.entries, key=lambda e: (e["tick"], e["idx"])):
            if e["status"] != "OK":
                continue
            if e["key"] in first:
                e["status"], e["duplicate_of"] = "DUPLICATE", first[e["key"]]
            else:
                first[e["key"]] = e["idx"]
        rows = [{"idx": e["idx"], "author": e["author"], "tick": e["tick"], "sha256": e["sha256"],
                 "status": e["status"], "reason": e.get("reason"), "duplicate_of": e.get("duplicate_of"),
                 "words_hex": None if e["words"] is None else [f"{w:08x}" for w in e["words"]]} for e in self.entries]
        body = json.dumps(rows, sort_keys=True, separators=(",", ":"))
        self.frozen_sha256 = hashlib.sha256(body.encode()).hexdigest()
        man = {"schema": "crucible6.claims/1", "K": self.K, "n_claims": len(rows), "ledger_sha256": self.frozen_sha256,
               "claims": rows}
        if path is not None:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(man, indent=1) + "\n")
        return man

    def testable(self) -> list[dict]:
        if self.frozen_sha256 is None:
            raise LedgerError("freeze the ledger before testing (claims are committed by hash first)")
        return [e for e in self.entries if e["status"] == "OK"]

    def claim(self, idx: int) -> Claim | None:
        return self.entries[idx].get("claim")


__all__ = ["ClaimLedger", "LedgerError"]
