"""Append-only, ordered, content-addressed theorem registry (contract v4 5.4).

Entry k may cite only entries with index < k (the kernel rejects `thm.j` for j >= len(registry) as
forward_or_self_reference), so the citation graph is a DAG by construction: circular or mutually recursive evidence
cannot be registered. Entries are appended **only** by `Registry.submit`, i.e. after `kernel.verify` ACCEPTs; there
is no method that edits or removes one. Every entry is chained to its predecessor by digest (genesis = sha256 of the
registry header), and its submission text is stored as a content-addressed blob, so any party can re-verify any
entry from scratch with `kernel.reverify(foundation, registry.prefix(k), entry)`. `Registry.loads` replays every
stored submission through the kernel and refuses a registry whose digests do not reproduce.

Duplicates: a submission equal, up to a sort-preserving renaming of variables, to a registered (stmt, ehyps, dv) is
verified but not appended; the verdict is returned with the earlier entry's index (credit stays with the earliest
entry; R2-F6). `appended(...)` tells whether a submit appended.

Anchoring (R2-F4): the digests in a dumped file only prove internal consistency (anyone can rewrite submitter, tick
or scope and recompute them). `anchor()` returns {foundation, scope, n, head}; the evaluator records it in its run
record, and `loads(..., expected=anchor)` refuses any file that does not reproduce it, which makes metadata
tamper-evident. `loads` raises only RegistryError (R2-F5).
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


def _line(x, what) -> str:
    if type(x) is not str or "\n" in x or not x.isascii():
        raise RegistryError(f"{what} must be single-line ascii")
    return x


def alpha_key(fd: Foundation, stmt, ehyps=(), dv=()):
    """(stmt, ehyps, dv) with variables renamed in order of first occurrence, per sort (the dedup key)."""
    ren, cnt = {}, {}

    def r(s):
        if s in fd.var_index and s not in ren:
            tc = fd.sort[s]
            cnt[tc] = cnt.get(tc, 0) + 1
            ren[s] = ("#var", tc, cnt[tc])              # a tuple never equals a symbol (R2 N5)
        return ren.get(s, s)
    k_stmt = tuple(r(s) for s in stmt)
    k_e = tuple(tuple(r(s) for s in e) for e in ehyps)
    return k_stmt, k_e, tuple(sorted(tuple(sorted((r(a), r(b)))) for a, b in dv))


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
        self.scope = _line(scope, "scope")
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
        """Index of the registered theorem equal to (stmt, ehyps, dv) up to renaming, or None."""
        return self._keys.get(alpha_key(self._fd, stmt, ehyps, dv))

    def anchor(self) -> dict:
        """What the evaluator records outside the file (R2-F4)."""
        return {"schema": SCHEMA, "foundation": self.foundation, "scope": self.scope, "n": len(self._entries),
                "head": self.head}

    def submit(self, thm: Theorem, budget: Budget = Budget(), submitter: str = "", tick: int = 0):
        """Verify and, on ACCEPT, append. Returns (verdict, index or None)."""
        _line(submitter, "submitter")
        if type(tick) is not int:
            raise RegistryError("tick must be an int")
        v = kernel.verify(self._fd, self, thm, budget)
        if not v.accepted:
            return v, None
        key = alpha_key(self._fd, thm.stmt, thm.ehyps, thm.dv)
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
        """As kernel.verify_text: malformed budget/text -> REJECT; text longer than budget.text_len -> UNKNOWN."""
        if type(budget) is not Budget or not budget.ok():
            return Verdict("REJECT", "malformed", "budget"), None
        if type(text) is not str:
            return Verdict("REJECT", "malformed", "text"), None
        if len(text) > budget.text_len:
            return Verdict("UNKNOWN", "text_len", f"len={len(text)}"), None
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
    def loads(cls, data: bytes, foundation: Foundation, budget: Budget = Budget(), expected: dict = None):
        """Rebuild by replaying every submission through the kernel. Raises RegistryError (and nothing else) if
        anything does not reproduce, or if `expected` (an anchor() recorded outside the file) differs."""
        try:
            d = json.loads(data)
            if d.get("schema") != SCHEMA or d.get("foundation") != foundation.hash:
                raise RegistryError("schema or foundation mismatch")
            reg = cls(foundation, d.get("scope", ""))
            for i, row in enumerate(d["entries"]):
                v, idx = reg.submit_text(row["text"], budget, row["submitter"], row["tick"])
                if idx != i or len(reg) != i + 1 or reg._entries[i].digest != row["digest"]:
                    raise RegistryError(f"entry {i} does not reproduce: {v.status} {v.reason} {v.detail}")
            if reg.head != d["head"]:
                raise RegistryError("head mismatch")
        except RegistryError:
            raise
        except Exception as e:                       # noqa: BLE001 - any malformed file is a RegistryError
            raise RegistryError(f"malformed registry file: {type(e).__name__}") from None
        if expected is not None and reg.anchor() != expected:
            raise RegistryError(f"anchor mismatch: file {reg.anchor()} vs recorded {expected}")
        return reg

    def truncate(self, n: int) -> None:
        """Drop the entries with index >= n, with their blobs and dedup keys: the rollback of an interrupted or
        refused append (formal.store, C6-ISO-11). Cost O(removed entries); no kernel work. `submit` appends the
        entry first and its blob and key after it, so this also repairs an append interrupted part-way."""
        if type(n) is not int or not 0 <= n <= len(self._entries):
            raise RegistryError(f"truncate: n must be an int in [0, {len(self._entries)}]")
        for e in self._entries[n:]:
            self._blobs.pop(e.proof_hash, None)
            k = alpha_key(self._fd, e.stmt, e.ehyps, e.dv)
            if self._keys.get(k, -1) >= n:
                del self._keys[k]
        del self._entries[n:]

    def appended(self, before: int) -> bool:
        """True if the registry grew since it had `before` entries (a submit appended rather than deduplicated)."""
        return len(self._entries) > before
