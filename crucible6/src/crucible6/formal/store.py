"""Bounded, incrementally persisted theorem registry for the verifier role (C6-ISO-11, review R-E11v5-2).

The verifier role (iso/verifier.py) used to rewrite the whole registry file after every append (O(N^2) bytes) and,
after a request interrupted by its CPU cap, rebuilt the registry by replaying every entry through the kernel with
no cap of its own (7.58 s for a 0.3 s cap after 40 entries of 180 KB). Nothing bounded the registry. `BoundedStore`
fixes the three, in the registry/verifier layer only: kernel.py, kernel semantics and `Registry`'s verification,
dedup, dumps and loads are unchanged, and Registry keeps no mutation method (E8/v2 measures those and never uses
this module; the rollback below is this module's own `_truncate`).

- **Budget** (`RegistryBudget`, declared by the experiment): entries and bytes per run and per learner. Bytes are the
  log-file bytes: the run total is the whole file, a learner's total is the bytes of its entries' lines. A submission
  that would append beyond any of the four limits is rolled back and gets UNKNOWN reason "registry" (detail
  run_entries, run_bytes, learner_entries or learner_bytes). A duplicate still gets the earlier entry's index.
  Learners are identified by the submitter string, mapped through `learners` (e.g. {"channel-0": "L0"}); by
  default each submitter is its own learner.
- **Incremental persistence** (`commit`, called outside any CPU cap): the new entries are appended to
  `registry.log` as JSON lines (opened O_APPEND, fsynced), then the small `anchor.json` is replaced atomically.
  Bytes written per append = that entry's line.
- **Capped recovery** (`restore`, after an interrupted request): truncate the in-memory registry back to the last
  committed entry (`_truncate`, O(removed entries), no kernel work) and check it against the committed
  anchor. On any mismatch the store fails closed: every later submit is UNKNOWN registry "unavailable" and commit
  raises. Nothing is ever replayed through the kernel inside a learner request.
- **Evaluator-side reading** (`load_log`): the full re-verification of a log against an anchor recorded outside the
  file, after the run; `snapshot` / `write_snapshot` give the c6reg/1 dump (`Registry.dumps` bytes) of the committed
  state for `Registry.loads`.

Log format (c6reglog/1): line 0 is the header {schema, registry_schema, foundation, scope, genesis}; line i+1 is
entry i as {i, text, submitter, tick, digest}. JSON with sorted keys and no spaces, one line each, ASCII. The file
can run ahead of the anchor (a crash between the log write and the anchor write) or end in a torn line: readers use
exactly the anchored number of entries.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass

from .kernel import Budget, Foundation, Theorem, Verdict
from .registry import SCHEMA, Registry, RegistryError, alpha_key

LOG_SCHEMA = "c6reglog/1"
LOG_NAME, ANCHOR_NAME, SNAPSHOT_NAME = "registry.log", "anchor.json", "registry.json"
REASON = "registry"


@dataclass(frozen=True)
class RegistryBudget:
    """Declared registry limits (defaults approved by the lead for C6-ISO-11; experiments declare their own)."""
    entries: int = 4096                    # entries per run
    bytes: int = 64 << 20                  # log-file bytes per run (header included)
    learner_entries: int = 1024            # entries per learner
    learner_bytes: int = 16 << 20          # log-line bytes of one learner's entries

    def ok(self) -> bool:
        return all(type(getattr(self, k)) is int and getattr(self, k) >= 0
                   for k in ("entries", "bytes", "learner_entries", "learner_bytes"))


def _truncate(reg: Registry, n: int) -> None:
    """Drop reg's entries with index >= n, with their blobs and dedup keys: the rollback of an interrupted or refused
    append, done here so that Registry itself keeps no mutation method. O(removed entries), no kernel work.
    Registry.submit appends the entry first and sets its blob and key after it, so this also repairs an append
    interrupted part-way (and a _truncate interrupted part-way can simply be repeated)."""
    if type(n) is not int or not 0 <= n <= len(reg._entries):
        raise RegistryError(f"truncate: n must be an int in [0, {len(reg._entries)}]")
    for e in reg._entries[n:]:
        reg._blobs.pop(e.proof_hash, None)
        k = alpha_key(reg._fd, e.stmt, e.ehyps, e.dv)
        if reg._keys.get(k, -1) >= n:
            del reg._keys[k]
    del reg._entries[n:]


def _dump_line(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def _write_atomic(path: str, data: bytes) -> None:
    tmp = os.path.join(os.path.dirname(path), "." + os.path.basename(path) + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class BoundedStore:
    """A `Registry` with a declared budget, an append-only log and capped recovery. It offers the registry
    interface the kernel, FormalEnv and the verifier use (foundation, entries, len, head, anchor, find, prefix, blob,
    submit, submit_text, appended), so it can stand wherever a Registry stands in the verifier role."""

    def __init__(self, directory: str, foundation: Foundation, scope: str = "",
                 budget: RegistryBudget = RegistryBudget(), learners: dict = None, fsync: bool = True):
        if type(budget) is not RegistryBudget or not budget.ok():
            raise RegistryError("budget must be a RegistryBudget of non-negative ints")
        self.reg = Registry(foundation, scope)
        self.budget, self.fsync = budget, bool(fsync)
        self.learners = {str(k): str(v) for k, v in (learners or {}).items()}
        self.dir = directory
        self.log_path = os.path.join(directory, LOG_NAME)
        self.anchor_path = os.path.join(directory, ANCHOR_NAME)
        header = _dump_line({"schema": LOG_SCHEMA, "registry_schema": SCHEMA, "foundation": self.reg.foundation,
                             "scope": self.reg.scope, "genesis": self.reg.genesis})
        fd = os.open(self.log_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, header)
            if self.fsync:
                os.fsync(fd)
        finally:
            os.close(fd)
        self.failed = ""
        self._committed = 0                                # entries in the log and the anchor
        self._file_bytes = len(header)
        self._learner_use: dict = {}                       # learner -> [entries, bytes], committed entries
        self._pending: dict = {}                           # index -> (digest, learner, line) of uncommitted entries
        self.committed_anchor = self.reg.anchor()
        _write_atomic(self.anchor_path, json.dumps(self.committed_anchor, sort_keys=True).encode())

    # ------------------------------------------------------------------ registry interface (delegated)
    @property
    def foundation(self) -> str:
        return self.reg.foundation

    @property
    def scope(self) -> str:
        return self.reg.scope

    @property
    def entries(self) -> tuple:
        return self.reg.entries

    def __len__(self) -> int:
        return len(self.reg)

    @property
    def head(self) -> str:
        return self.reg.head

    def anchor(self) -> dict:
        return self.reg.anchor()

    def find(self, stmt, ehyps=(), dv=()):
        return self.reg.find(stmt, ehyps, dv)

    def prefix(self, n: int):
        return self.reg.prefix(n)

    def blob(self, proof_hash: str) -> bytes:
        return self.reg.blob(proof_hash)

    def appended(self, before: int) -> bool:
        return self.reg.appended(before)

    # ------------------------------------------------------------------ bounded submission
    def learner(self, submitter: str) -> str:
        return self.learners.get(submitter, submitter)

    def submit(self, thm: Theorem, budget: Budget = Budget(), submitter: str = "", tick: int = 0):
        return self._bounded(lambda: self.reg.submit(thm, budget, submitter, tick))

    def submit_text(self, text: str, budget: Budget = Budget(), submitter: str = "", tick: int = 0):
        return self._bounded(lambda: self.reg.submit_text(text, budget, submitter, tick))

    def _line(self, i: int):
        """(learner, log line) of entry i, cached while it is uncommitted."""
        e = self.reg._entries[i]
        got = self._pending.get(i)
        if got is None or got[0] != e.digest:
            line = _dump_line({"i": i, "text": self.reg.blob(e.proof_hash).decode("ascii"),
                               "submitter": e.submitter, "tick": e.tick, "digest": e.digest})
            got = self._pending[i] = (e.digest, self.learner(e.submitter), line)
        return got[1], got[2]

    def _over(self) -> str:
        """The first limit the in-memory registry exceeds ('' if none)."""
        run_n, run_b = len(self.reg), self._file_bytes
        use = {k: list(v) for k, v in self._learner_use.items()}
        for i in range(self._committed, len(self.reg)):
            who, line = self._line(i)
            run_b += len(line)
            u = use.setdefault(who, [0, 0])
            u[0], u[1] = u[0] + 1, u[1] + len(line)
        b = self.budget
        if run_n > b.entries:
            return "run_entries"
        if run_b > b.bytes:
            return "run_bytes"
        for n, nb in use.values():
            if n > b.learner_entries:
                return "learner_entries"
            if nb > b.learner_bytes:
                return "learner_bytes"
        return ""

    def _bounded(self, fn):
        if self.failed:
            return Verdict("UNKNOWN", REASON, "unavailable"), None
        before = len(self.reg)
        v, idx = fn()
        if len(self.reg) == before:
            return v, idx
        over = self._over()
        if over:
            _truncate(self.reg, before)
            for i in [i for i in self._pending if i >= before]:
                del self._pending[i]
            return Verdict("UNKNOWN", REASON, over), None
        return v, idx

    # ------------------------------------------------------------------ persistence and recovery
    def commit(self) -> int:
        """Append the uncommitted entries to the log (fsync), then replace anchor.json. Returns the bytes appended.
        Call outside any CPU cap. Raises RegistryError (and fails closed) if the write fails."""
        if self.failed:
            raise RegistryError(f"store unavailable: {self.failed}")
        n = len(self.reg)
        if n == self._committed:
            return 0
        rows = [self._line(i) for i in range(self._committed, n)]
        data = b"".join(line for _w, line in rows)
        try:
            fd = os.open(self.log_path, os.O_WRONLY | os.O_APPEND)
            try:
                view = memoryview(data)
                while view:
                    view = view[os.write(fd, view):]
                if self.fsync:
                    os.fsync(fd)
            finally:
                os.close(fd)
            anchor = self.reg.anchor()
            _write_atomic(self.anchor_path, json.dumps(anchor, sort_keys=True).encode())
        except OSError as e:
            self.failed = f"commit failed: {type(e).__name__}"
            raise RegistryError(self.failed) from None
        for who, line in rows:
            u = self._learner_use.setdefault(who, [0, 0])
            u[0], u[1] = u[0] + 1, u[1] + len(line)
        self._file_bytes += len(data)
        self._committed = n
        self._pending.clear()
        self.committed_anchor = anchor
        return len(data)

    def restore(self) -> None:
        """After a request interrupted by a cap: drop every uncommitted entry (no kernel replay) and check the result
        against the committed anchor. Raises RegistryError and fails closed if it does not match."""
        try:
            if len(self.reg) > self._committed:
                _truncate(self.reg, self._committed)
            self._pending.clear()
            if self.reg.anchor() != self.committed_anchor:
                raise RegistryError("in-memory registry does not match the committed anchor")
        except Exception as e:                       # noqa: BLE001 - any inconsistency fails closed
            self.failed = f"restore failed: {type(e).__name__}"
            raise RegistryError(self.failed) from None

    def usage(self) -> dict:
        """Committed usage against the budget (for the verifier's status)."""
        return {"entries": self._committed, "bytes": self._file_bytes, "budget": asdict(self.budget),
                "learners": {k: {"entries": v[0], "bytes": v[1]} for k, v in sorted(self._learner_use.items())},
                "failed": self.failed or None}

    def snapshot(self) -> bytes:
        """The committed registry as c6reg/1 bytes (exactly Registry.dumps), for Registry.loads."""
        if len(self.reg) != self._committed:
            raise RegistryError("uncommitted entries: commit() or restore() first")
        return self.reg.dumps()

    def write_snapshot(self, name: str = SNAPSHOT_NAME) -> str:
        """Write snapshot() to `name` in the store directory (atomically); returns its sha256 (the `dump` op)."""
        data = self.snapshot()
        _write_atomic(os.path.join(self.dir, name), data)
        return hashlib.sha256(data).hexdigest()


def read_log(data: bytes, expected: dict = None) -> tuple:
    """(header, rows) of a c6reglog/1 file: exactly expected['n'] entries if an anchor is given, else every complete
    line. A torn final line, or complete lines beyond the anchor, are ignored. Raises RegistryError only."""
    try:
        lines = data.split(b"\n")
        complete = lines[:-1]                              # the part after the last newline is torn or empty
        header = json.loads(complete[0])
        if header.get("schema") != LOG_SCHEMA or header.get("registry_schema") != SCHEMA:
            raise RegistryError("not a c6reglog/1 file")
        body = complete[1:]
        n = len(body) if expected is None else expected["n"]
        if type(n) is not int or not 0 <= n <= len(body):
            raise RegistryError(f"log has {len(body)} complete entries, anchor needs {n}")
        rows = [json.loads(x) for x in body[:n]]
        for i, r in enumerate(rows):
            if r.get("i") != i:
                raise RegistryError(f"log line {i + 1} is not entry {i}")
    except RegistryError:
        raise
    except Exception as e:                           # noqa: BLE001 - any malformed file is a RegistryError
        raise RegistryError(f"malformed registry log: {type(e).__name__}") from None
    return header, rows


def load_log(data: bytes, foundation: Foundation, budget: Budget = Budget(), expected: dict = None) -> Registry:
    """Evaluator-side full re-verification of a log (after the run): every anchored entry is replayed through the
    kernel by `Registry.loads`, which refuses anything that does not reproduce `expected` (an anchor recorded
    outside the file). Raises RegistryError only."""
    header, rows = read_log(data, expected)
    if header.get("foundation") != foundation.hash:
        raise RegistryError("schema or foundation mismatch")
    dump = {"schema": SCHEMA, "foundation": header["foundation"], "scope": header.get("scope", ""),
            "head": rows[-1].get("digest") if rows else header.get("genesis"),
            "entries": [{k: r.get(k) for k in ("text", "submitter", "tick", "digest")} for r in rows]}
    return Registry.loads(json.dumps(dump, sort_keys=True, separators=(",", ":")).encode(), foundation, budget,
                          expected=expected)
