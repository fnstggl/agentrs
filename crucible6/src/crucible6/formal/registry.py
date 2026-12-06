"""Append-only, ordered, content-addressed theorem registry (contract v4 5.4).

Entry k may cite only entries with index < k (the kernel rejects `thm.j` for j >= len(registry) as
forward_or_self_reference), so the citation graph is a DAG by construction: circular or mutually recursive evidence
cannot be registered. Entries are appended **only** by `Registry.submit`, i.e. after `kernel.verify` ACCEPTs; there
is no method that edits or removes one. Every entry is chained to its predecessor by digest (genesis = sha256 of the
registry header), and its submission text is stored as a content-addressed blob, so any party can re-verify any
entry from scratch with `kernel.reverify(foundation, registry.prefix(k), entry)`. `Registry.loads` replays every
stored submission through the kernel and refuses a registry whose digests do not reproduce.

Duplicates: a submission whose (stmt, ehyps, dv) is already registered is verified but not appended; the verdict is
returned together with the earlier entry's index (credit stays with the earliest entry).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from . import kernel
from .kernel import PROVABLE, Budget, Foundation, Theorem, Verdict

SCHEMA = "c6reg/1"


class RegistryError(ValueError):
    pass


@dataclass(frozen=True)
class Entry:
    index: int
    stmt: tuple
    ehyps: tuple
    dv: tuple
    proof: tuple
    proof_hash: str               # sha256 of the canonical c6thm/1 submission text (the stored blob)
    deps: tuple                   # foundation $a labels used, transitively (computed by the kernel)
    steps: int                    # kernel steps of the accepted proof
    submitter: str
    tick: int
    prev: str                     # digest of entry index - 1 (or the genesis digest)
    digest: str

    @property
    def conditional(self) -> bool:
        return bool(self.ehyps)

    @property
    def unconditional(self) -> bool:
        """Counts as an unconditional result: no essential hypotheses and a |- statement."""
        return not self.ehyps and self.stmt[0] == PROVABLE


def _digest(index, prev, proof_hash, deps, steps, submitter, tick) -> str:
    body = "\n".join([SCHEMA, str(index), prev, proof_hash, " ".join(deps), str(steps), submitter, str(tick)])
    return hashlib.sha256(body.encode("ascii")).hexdigest()


class RegistryView:
    """A read-only prefix of a registry (what the kernel sees when re-verifying entry k)."""

    def __init__(self, foundation_hash: str, entries: tuple):
        self.foundation = foundation_hash
        self.entries = entries


class Registry:
    def __init__(self, foundation: Foundation, scope: str = ""):
        if not isinstance(foundation, Foundation):
            raise RegistryError("foundation must be a kernel.Foundation")
        self._fd = foundation
        self.foundation = foundation.hash
        self.scope = str(scope)
        self._entries: list = []
        self._blobs: dict = {}
        self._keys: dict = {}
        self.genesis = hashlib.sha256(f"{SCHEMA}\n{foundation.hash}\n{self.scope}".encode("ascii")).hexdigest()

    @property
    def entries(self) -> tuple:
        return tuple(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def head(self) -> str:
        return self._entries[-1].digest if self._entries else self.genesis

    def prefix(self, n: int) -> RegistryView:
        return RegistryView(self.foundation, tuple(self._entries[:n]))

    def blob(self, proof_hash: str) -> bytes:
        return self._blobs[proof_hash]

    def find(self, stmt, ehyps=(), dv=()):
        return self._keys.get((tuple(stmt), tuple(ehyps), tuple(dv)))

    def submit(self, thm: Theorem, budget: Budget = Budget(), submitter: str = "", tick: int = 0):
        """Verify and, on ACCEPT, append. Returns (verdict, index or None)."""
        if not isinstance(submitter, str) or "\n" in submitter or not submitter.isascii():
            raise RegistryError("submitter must be single-line ascii")
        v = kernel.verify(self._fd, self, thm, budget)
        if not v.accepted:
            return v, None
        key = (thm.stmt, thm.ehyps, thm.dv)
        if key in self._keys:
            return v, self._keys[key]
        text = kernel.format_theorem(thm).encode("ascii")
        ph = hashlib.sha256(text).hexdigest()
        idx, prev = len(self._entries), self.head
        e = Entry(idx, thm.stmt, thm.ehyps, thm.dv, thm.proof, ph, v.deps, v.steps, submitter, int(tick), prev,
                  _digest(idx, prev, ph, v.deps, v.steps, submitter, int(tick)))
        self._entries.append(e)
        self._blobs[ph] = text
        self._keys[key] = idx
        return v, idx

    def submit_text(self, text: str, budget: Budget = Budget(), submitter: str = "", tick: int = 0):
        try:
            thm = kernel.parse_theorem(text)
        except kernel.FormalError as e:
            return Verdict("REJECT", "malformed", str(e.args[0])), None
        return self.submit(thm, budget, submitter, tick)

    def reverify(self, index: int, budget: Budget = Budget()) -> Verdict:
        e = self._entries[index]
        return kernel.reverify(self._fd, self.prefix(index), e, budget)

    def dumps(self) -> bytes:
        rows = [{"text": self._blobs[e.proof_hash].decode("ascii"), "submitter": e.submitter, "tick": e.tick,
                 "digest": e.digest} for e in self._entries]
        return json.dumps({"schema": SCHEMA, "foundation": self.foundation, "scope": self.scope,
                           "head": self.head, "entries": rows}, sort_keys=True, separators=(",", ":")).encode()

    @classmethod
    def loads(cls, data: bytes, foundation: Foundation, budget: Budget = Budget()) -> "Registry":
        """Rebuild by replaying every submission through the kernel; any mismatch raises RegistryError."""
        d = json.loads(data)
        if d.get("schema") != SCHEMA or d.get("foundation") != foundation.hash:
            raise RegistryError("schema or foundation mismatch")
        reg = cls(foundation, d.get("scope", ""))
        for i, row in enumerate(d["entries"]):
            v, idx = reg.submit_text(row["text"], budget, row["submitter"], row["tick"])
            if idx != i or reg._entries[i].digest != row["digest"]:
                raise RegistryError(f"entry {i} does not reproduce: {v.status} {v.reason} {v.detail}")
        if reg.head != d["head"]:
            raise RegistryError("head mismatch")
        return reg
