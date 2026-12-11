"""The persistent knowledge repository: plain files in their own git repository, written only through atomic,
validated transactions.

Layout of a repository directory::

    repo.json                  format + configuration (docket cap, provenance policy)
    KNOWLEDGE.md               what this directory is (for humans and coding agents)
    entries/<kind>/<id>.md     one entry per file: header (key: value) + blank line + body
    entries/<kind>/<id>.payload.json   opaque payload (mechanisms, skills, raw evidence), hash in the header
    briefings/_global.md       curated briefing for the global scope
    briefings/<a>/<b>.md       curated briefing for scope a/b
    journal.jsonl              one line per transaction: parent snapshot, tick, author, message, operations
    .git/                      every commit is one transaction; snapshot id = commit sha; the commit's git author
                               and committer name its writer (``learner:L2``, ``human:hand-edit``, ``system:init``)
    .git/refs/swm2/discarded/  heads left behind by ``restore(..., mode="reset")`` (kept, never deleted)

A transaction stages edits in memory, validates the post-state, writes the files and commits; any failure
before the commit restores the working tree to HEAD, so the on-disk state is always a committed snapshot.
A process that dies between writing and committing leaves a dirty tree (and, if git itself was killed, git lock
files), which ``Repository.open`` resets: HEAD is never moved and no commit is added by crash recovery.
hermit's Trainer also commits the adapter once per learning step (I_hermit.md §2.11); here the unit of
commit is the learner's transaction and validation happens before, not after, the write.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from .gitstore import AUTHOR_EMAIL_DOMAIN, IDENTITY, Git, author_class, canonical_author, git_identity
from .hygiene import policy_errors
from .retrieval import Embedder
from .schema import (KIND_PREFIX, KINDS, DriftEvent, Entry, FormatError, ValidationError, entry_from_files,
                     entry_to_files, norm_path, path_ok, slugify, union, validate_entry)
from .view import KnowledgeView

FORMAT = "swm2.knowledge/1"
DEFAULT_CONFIG = {
    "format": FORMAT,
    "docket_max_open": 24,  # hermit caps the docket at 12 open cases (docket.py:36); ours spans many scopes
    "require_provenance_entries": False,  # if True, every derived_from id must be an entry of the repository
}
KNOWLEDGE_MD = """# Knowledge repository (swm2.knowledge)

Plain files, versioned by git; written only through `swm2.knowledge.Repository` transactions.

- `entries/<kind>/<id>.md`: one typed entry per file. Header lines `key: value` (strings raw or JSON-quoted,
  structured values JSON), one blank line, then the body in plain language.
  kinds: fact, rule (business knowledge), mechanism (world-model hypothesis, opaque payload), skill (program
  reference, opaque payload), example (worked example), question (docket), episode (evidence record),
  contradiction (conflicting entries + their evidence).
- `entries/<kind>/<id>.payload.json`: the opaque payload; `payload_sha256` in the header must match.
- `briefings/_global.md`, `briefings/<scope path>.md`: curated briefings per scope.
- `journal.jsonl`: one line per transaction.

Every entry has: id, kind, scope (paths where it applies, scope_not where it does not, when / not_when in
words), dated validity (first_seen_t, last_confirmed_t, valid_from_t, valid_to_t, superseded_by, drift),
provenance (derived_from), status (hypothesis / confirmed / contradicted / retired), evidence_for /
evidence_against, a brief of at most 300 characters and a body. Superseded entries are retired, never deleted.
Schema adapted from hermit's MWM memory entries (Apache-2.0; see swm2/knowledge/NOTICE).
"""


HAND_EDIT_AUTHOR = "human:hand-edit"  # git author of every commit_working_tree commit, whoever claims the edit
INIT_AUTHOR = "system:init"
RESTORE_AUTHOR = "system:restore"
HUMAN_CLASSES = ("human", "external")  # author classes that count as human-authored (criterion A)
DISCARDED_REFS = "refs/swm2/discarded/"
CONTENT_DIGEST_VERSION = "swm2.knowledge.content/1"
CONTENT_DIGEST_EXCLUDES = ("journal.jsonl",)  # the only tracked file whose bytes depend on commit times


class LockError(RuntimeError):
    pass


_HELD: set[str] = set()  # lock files held by this process


@dataclasses.dataclass
class CommitResult:
    snapshot_id: str | None  # None when the transaction changed nothing
    tree_id: str | None
    message: str
    changed: list[str]
    briefings: list[str]
    ops: list[dict[str, Any]]


# ================================================================================================ transaction
class Transaction:
    """Stage edits against the repository's HEAD, then ``commit()`` (validate, write, git commit) or
    ``rollback()``. Reads inside the transaction (``get``, ``peek``, ``entries``) see the staged state.

    Use as a context manager: commits on normal exit, rolls back if the block raises.
    """

    def __init__(self, repo: "Repository", message: str, t: int | None, author: str):
        self.repo = repo
        self.message = message
        self.t = t
        self.author = author
        self.git_author = canonical_author(author)  # git author + committer name of this transaction's commit
        self.claimed_author: str | None = None  # commit_working_tree: who the caller says made the hand edit
        self.base = repo.view
        self._staged: dict[str, Entry] = {}
        self._briefings: dict[str, str | None] = {}
        self.ops: list[dict[str, Any]] = []
        self.state = "open"
        self.result: CommitResult | None = None

    # ------------------------------------------------------------------------------------------ context
    def __enter__(self) -> "Transaction":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            if self.state == "open":
                self.rollback()
            return False
        if self.state == "open":
            self.commit()
        return False

    def _check_open(self) -> None:
        if self.state != "open":
            raise RuntimeError(f"transaction is {self.state}")

    # ------------------------------------------------------------------------------------------ reads
    def exists(self, entry_id: str) -> bool:
        return entry_id in self._staged or entry_id in self.base

    def peek(self, entry_id: str) -> Entry | None:
        if entry_id in self._staged:
            return self._staged[entry_id]
        return self.base.peek(entry_id)

    def get(self, entry_id: str) -> Entry:
        e = self.peek(entry_id)
        if e is None:
            raise KeyError(entry_id)
        return copy.deepcopy(e)

    def entries(self, kinds: Sequence[str] | None = None, statuses: Sequence[str] | None = None) -> Iterator[Entry]:
        """Staged state, sorted by id (objects are not copied -- do not mutate; use ``edit``)."""
        ids = sorted(set(self.base.ids()) | set(self._staged))
        for i in ids:
            e = self.peek(i)
            if e is not None and (kinds is None or e.kind in kinds) and (statuses is None or e.status in statuses):
                yield e

    def staged_ids(self) -> list[str]:
        return sorted(self._staged)

    def view(self) -> KnowledgeView:
        """A read-only view of the staged state (for reports and previews)."""
        ents = {e.id: e for e in self.entries()}
        brief = self.base.briefings()
        for p, txt in self._briefings.items():
            if txt:
                brief[p] = txt
            else:
                brief.pop(p, None)
        return KnowledgeView(ents, brief, self.base.config, snapshot_id=None)

    # ------------------------------------------------------------------------------------------ writes
    def _stage(self, e: Entry, op: str, **info: Any) -> Entry:
        self._check_open()
        self._staged[e.id] = e
        self.ops.append({"op": op, "id": e.id, **info})
        return e

    def new_id(self, kind: str, hint: str) -> str:
        base = f"{KIND_PREFIX.get(kind, 'k')}-{slugify(hint)}"
        cand, n = base, 2
        while self.exists(cand):
            cand, n = f"{base}-{n}", n + 1
        return cand

    def add(self, entry: Entry) -> Entry:
        """Add a new entry (its id must be unused). Defaults: first_seen_t = valid_from_t = the transaction's t."""
        if self.exists(entry.id):
            raise ValidationError([f"[{entry.id}] already exists (use put/edit to change it)"])
        e = copy.deepcopy(entry)
        if e.first_seen_t is None:
            e.first_seen_t = self.t
        return self._stage(e, "add", kind=e.kind)

    def put(self, entry: Entry) -> Entry:
        """Add or replace an entry wholesale (the kind of an existing id cannot change)."""
        old = self.peek(entry.id)
        if old is not None and old.kind != entry.kind:
            raise ValidationError([f"[{entry.id}] kind cannot change ({old.kind} -> {entry.kind})"])
        e = copy.deepcopy(entry)
        if old is None and e.first_seen_t is None:
            e.first_seen_t = self.t
        return self._stage(e, "put" if old is not None else "add", kind=e.kind)

    def edit(self, entry_id: str, fn: Callable[[Entry], Any] | None = None, **fields: Any) -> Entry:
        """Change an existing entry: ``edit(id, brief=..., status=...)`` or ``edit(id, lambda e: ...)``."""
        e = self.get(entry_id)
        for k, v in fields.items():
            if k in ("id", "kind"):
                raise ValidationError([f"[{entry_id}] {k} cannot be edited"])
            if not hasattr(e, k):
                raise ValidationError([f"[{entry_id}] no field {k!r}"])
            setattr(e, k, copy.deepcopy(v))
        if fn is not None:
            fn(e)
        return self._stage(e, "edit", fields=sorted(fields))

    def confirm(self, entry_id: str, evidence: Sequence[str] | str, *, t: int | None = None,
                promote: bool = False) -> Entry:
        """Record confirming evidence: evidence_for += ids, last_confirmed_t = max(.., t). ``promote`` sets
        status 'confirmed' (the learner decides when a hypothesis is confirmed)."""
        ev = [evidence] if isinstance(evidence, str) else list(evidence)
        t = self.t if t is None else t
        e = self.get(entry_id)
        e.evidence_for = union(e.evidence_for, ev)
        if t is not None:
            e.last_confirmed_t = t if e.last_confirmed_t is None else max(e.last_confirmed_t, t)
            if e.first_seen_t is None or t < e.first_seen_t:  # evidence older than the entry
                e.first_seen_t = t
        if promote and e.status in ("hypothesis", "contradicted"):
            e.status = "confirmed"
        return self._stage(e, "confirm", evidence=ev, t=t)

    def contradict(self, entry_id: str, evidence: Sequence[str] | str, *, t: int | None = None,
                   demote: bool = False) -> Entry:
        """Record contradicting evidence; ``demote`` sets status 'contradicted'."""
        ev = [evidence] if isinstance(evidence, str) else list(evidence)
        e = self.get(entry_id)
        e.evidence_against = union(e.evidence_against, ev)
        if demote and e.status != "retired":
            e.status = "contradicted"
        return self._stage(e, "contradict", evidence=ev, t=self.t if t is None else t)

    def retire(self, entry_id: str, *, reason: str = "", t: int | None = None) -> Entry:
        """Retire without replacement (kept on disk, out of the catalog)."""
        t = self.t if t is None else t
        e = self.get(entry_id)
        e.status = "retired"
        if t is not None and e.valid_to_t is None:
            e.valid_to_t = t
        if reason:
            e.meta = {**e.meta, "retired_reason": reason}
        return self._stage(e, "retire", reason=reason, t=t)

    def supersede(self, old_id: str, new: Entry | str, *, t: int | None = None,
                  evidence: Sequence[str] = (), note: str = "", drift: bool = True) -> Entry:
        """``new`` replaces ``old_id`` from tick ``t``: old -> retired, superseded_by = new, valid_to_t = t;
        new gets links.supersedes += old and (``drift``) a DriftEvent(t, old, new, evidence). ``new`` is an Entry
        (added or replaced) or the id of an existing entry. Nothing is deleted: the old value and its dates stay
        (hermit author-knowledge: "what is demoted may hold again later")."""
        t = self.t if t is None else t
        new_e = self.put(new) if isinstance(new, Entry) else self.get(new)
        if new_e.id == old_id:
            raise ValidationError([f"[{old_id}] cannot supersede itself"])
        new_e = copy.deepcopy(new_e)
        old = self.get(old_id)
        old.status = "retired"
        old.superseded_by = new_e.id
        if t is not None:
            old.valid_to_t = t
            if new_e.valid_from_t is None:
                new_e.valid_from_t = t
        new_e.add_link("supersedes", old_id)
        new_e.derived_from = union(new_e.derived_from, evidence)
        if drift:
            new_e.drift = list(new_e.drift) + [DriftEvent(t=t, before=old_id, after=new_e.id,
                                                          evidence=list(evidence), note=note)]
        self._stage(old, "supersede_old", by=new_e.id, t=t)
        return self._stage(new_e, "supersede_new", replaces=old_id, t=t, evidence=list(evidence), note=note)

    def record_drift(self, entry_id: str, *, before: str, after: str, evidence: Sequence[str] = (),
                     note: str = "", t: int | None = None) -> Entry:
        """A value change inside one entry (e.g. a threshold moved) without replacing the entry."""
        t = self.t if t is None else t
        e = self.get(entry_id)
        e.drift = list(e.drift) + [DriftEvent(t=t, before=before, after=after, evidence=list(evidence), note=note)]
        return self._stage(e, "drift", t=t)

    def link(self, src: str, rel: str, *targets: str) -> Entry:
        e = self.get(src)
        e.add_link(rel, *targets)
        return self._stage(e, "link", rel=rel, targets=list(targets))

    def unlink(self, src: str, rel: str, *targets: str) -> Entry:
        e = self.get(src)
        cur = [x for x in e.links.get(rel, []) if x not in targets]
        if cur:
            e.links[rel] = cur
        else:
            e.links.pop(rel, None)
        return self._stage(e, "unlink", rel=rel, targets=list(targets))

    def set_briefing(self, scope: str, text: str) -> None:
        """Curated briefing for a scope ('' = global). Empty text removes it."""
        self._check_open()
        p = norm_path(scope)
        if not path_ok(p):
            raise ValidationError([f"bad briefing scope {scope!r}"])
        self._briefings[p] = (text if text.endswith("\n") else text + "\n") if text else None
        self.ops.append({"op": "briefing", "scope": p, "chars": len(text or "")})

    def note(self, **info: Any) -> None:
        """Attach free-form information to this transaction's journal line."""
        self.ops.append({"op": "note", **info})

    # ------------------------------------------------------------------------------------------ validate
    def validate(self) -> list[str]:
        errs: list[str] = []
        cfg = self.repo.config
        for i, e in sorted(self._staged.items()):
            errs += validate_entry(e)
            base = self.base.peek(i)
            if base is not None and base.kind != e.kind:
                errs.append(f"[{i}] kind cannot change")
            refs: list[tuple[str, str]] = []
            if e.superseded_by:
                refs.append(("superseded_by", e.superseded_by))
            refs += [(f"links.{r}", x) for r, xs in e.links.items() for x in xs]
            if e.question is not None:
                refs += [("question.about", x) for x in e.question.about]
                refs += [("candidate.entry_id", c.entry_id) for c in e.question.candidates if c.entry_id]
            if e.contradiction is not None:
                refs += [("contradiction.entries", x) for x in e.contradiction.entries]
                if e.contradiction.question:
                    refs.append(("contradiction.question", e.contradiction.question))
            if cfg.get("require_provenance_entries"):
                refs += [("derived_from", x) for x in e.derived_from]
            for where, x in refs:
                if not self.exists(x):
                    errs.append(f"[{i}] {where} -> {x!r} does not exist")
            # supersession chain must not cycle
            seen = {i}
            cur = e
            while cur is not None and cur.superseded_by:
                nxt = cur.superseded_by
                if nxt in seen:
                    errs.append(f"[{i}] superseded_by chain has a cycle through {nxt!r}")
                    break
                seen.add(nxt)
                cur = self.peek(nxt)
        n_open = sum(1 for e in self.entries(kinds=("question",))
                     if e.question is not None and e.question.state == "open")
        cap = int(cfg.get("docket_max_open", 0) or 0)
        touched_open = any(e.kind == "question" and e.question is not None and e.question.state == "open"
                           for e in self._staged.values())
        if cap and n_open > cap and touched_open:
            errs.append(f"docket full: {n_open} open questions (max {cap}) -- close or merge one first "
                        f"(or open it with overflow='merge' / 'defer')")
        if cfg.get("write_policy") == "enforce":  # R2.2/R2.3 write policy, opt-in per repository (hygiene.py)
            errs += policy_errors(self)
        return errs

    # ------------------------------------------------------------------------------------------ commit
    def commit(self) -> CommitResult:
        self._check_open()
        errs = self.validate()
        if errs:
            self.rollback()
            raise ValidationError(errs)
        changed = {i: e for i, e in self._staged.items()
                   if self.base.peek(i) is None or dataclasses.asdict(self.base.peek(i)) != dataclasses.asdict(e)}
        brief_changed = {p: t for p, t in self._briefings.items() if (self.base.briefing(p) or None) != t}
        if not changed and not brief_changed:
            self.state = "committed"
            self.result = CommitResult(None, None, self.message, [], [], self.ops)
            self.repo._end(self)
            return self.result
        try:
            sid, tree = self.repo._write_and_commit(self, changed, brief_changed)
        except BaseException:
            self.state = "failed"
            self.repo._recover()
            self.repo._end(self)
            raise
        self.repo._after_commit(sid, changed, brief_changed)
        self.state = "committed"
        self.result = CommitResult(sid, tree, self.message, sorted(changed), sorted(brief_changed), self.ops)
        self.repo._end(self)
        return self.result

    def rollback(self) -> None:
        if self.state != "open":
            return
        self._staged.clear()
        self._briefings.clear()
        self.state = "rolled_back"
        self.repo._end(self)


# ================================================================================================ repository
@dataclasses.dataclass
class SnapshotInfo:
    snapshot_id: str
    tree_id: str
    time: int
    message: str


class Repository:
    """A knowledge repository on disk. ``Repository.init(path)`` creates one; ``Repository.open(path)`` loads
    one (and recovers from an interrupted commit). Reads go through ``repo.view`` (a ``KnowledgeView`` of
    HEAD) or the shortcut methods below; writes only through ``repo.transaction(...)``."""

    def __init__(self, root: Path | str, *, embedder: Embedder | None = None, _create: bool = False,
                 config: Mapping[str, Any] | None = None):
        self.root = Path(root)
        self.git = Git(self.root)
        self.embedder = embedder
        self._tx: Transaction | None = None
        self._lock_fd: int | None = None
        self.recovered = False
        self.recovery: dict[str, Any] | None = None  # what the last crash recovery discarded (head never moves)
        self.last_restore: dict[str, Any] | None = None
        self._digests: dict[str, str] = {}  # tree id -> content digest
        if _create:
            self._create(config)
        if not (self.root / "repo.json").is_file() or not (self.root / ".git").exists():
            raise FileNotFoundError(f"{self.root} is not a knowledge repository (use Repository.init)")
        self.config: dict[str, Any] = {**DEFAULT_CONFIG, **json.loads((self.root / "repo.json").read_text())}
        if self.config.get("format") != FORMAT:
            raise FormatError(f"unsupported repository format {self.config.get('format')!r}")
        if self.git.is_dirty() or self.git.stale_locks():  # an interrupted commit: reset, but only if no live
            # writer holds the lock
            try:
                self._acquire()
            except LockError:
                pass
            else:
                try:
                    self._recover()
                finally:
                    self._release()
        self.view = self._load_head()

    # ------------------------------------------------------------------------------------------ lifecycle
    @classmethod
    def init(cls, root: Path | str, *, config: Mapping[str, Any] | None = None,
             embedder: Embedder | None = None, exist_ok: bool = False) -> "Repository":
        root = Path(root)
        if (root / "repo.json").exists():
            if exist_ok:
                return cls(root, embedder=embedder)
            raise FileExistsError(f"{root} already holds a knowledge repository")
        return cls(root, embedder=embedder, _create=True, config=config)

    @classmethod
    def open(cls, root: Path | str, *, embedder: Embedder | None = None) -> "Repository":
        return cls(root, embedder=embedder)

    def _create(self, config: Mapping[str, Any] | None) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        if any(p.name != ".git" for p in self.root.iterdir()):
            raise FileExistsError(f"{self.root} is not empty")
        self.git.init()
        cfg = {**DEFAULT_CONFIG, **(config or {}), "format": FORMAT}
        (self.root / "repo.json").write_text(json.dumps(cfg, indent=1, sort_keys=True) + "\n")
        (self.root / "KNOWLEDGE.md").write_text(KNOWLEDGE_MD)
        (self.root / ".gitignore").write_text(".knowledge.lock\n.cache/\n")
        (self.root / "journal.jsonl").write_text("")
        for k in KINDS:
            d = self.root / "entries" / k
            d.mkdir(parents=True, exist_ok=True)
            (d / ".keep").write_text("")
        (self.root / "briefings").mkdir(exist_ok=True)
        (self.root / "briefings" / ".keep").write_text("")
        with self.git.identity(*git_identity(INIT_AUTHOR)):
            self.git.commit_all("init knowledge repository")

    def _recover(self) -> None:
        """Bring the working tree back to HEAD (an interrupted or failed commit leaves it dirty, and a killed git
        leaves its lock files). HEAD is never moved and no commit is made: the committed state is already the last
        consistent one, journal included, so only the working tree and index are reset. Call only while holding
        the lock."""
        locks = self.git.clear_stale_locks()
        if locks or self.git.is_dirty():
            paths = self.git.dirty_paths()
            self.git.reset_hard()
            self.recovered = True
            self.recovery = {"head": self.git.head(), "discarded_paths": paths[:200],
                             "n_discarded_paths": len(paths), "stale_git_locks": locks}

    @property
    def head(self) -> str:
        h = self.git.head()
        assert h is not None
        return h

    def _load_head(self) -> KnowledgeView:
        """State is always read from the committed objects of HEAD, never from the working tree, so a reader
        cannot observe a half-written transaction of another process."""
        return self.view_at(self.head)

    def refresh(self) -> bool:
        """Reload if another process committed since we loaded. Returns True if reloaded."""
        h = self.git.head()
        if h != self.view.snapshot_id:
            self.view = self._load_head()
            return True
        return False

    # ------------------------------------------------------------------------------------------ locking
    def _acquire(self) -> None:
        """Exclusive writer lock: a lock file holding the owner's pid. A lock whose process is dead is stale and
        is taken over; within one process, held locks are tracked so two handles on one directory exclude each
        other too."""
        path = self.root / ".knowledge.lock"
        key = str(path.resolve())
        for _ in range(2):
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                self._lock_fd = fd
                _HELD.add(key)
                return
            except FileExistsError:
                try:
                    pid = int(path.read_text().strip() or "0")
                except (OSError, ValueError):
                    pid = 0
                if pid == os.getpid() and key in _HELD:
                    raise LockError(f"{self.root} is locked by another handle in this process")
                if pid and pid != os.getpid() and _pid_alive(pid):
                    raise LockError(f"{self.root} is locked by process {pid}")
                try:
                    path.unlink()  # stale lock (dead process)
                except FileNotFoundError:
                    pass
        raise LockError(f"could not lock {self.root}")

    def _release(self) -> None:
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None
            path = self.root / ".knowledge.lock"
            _HELD.discard(str(path.resolve()))
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    # ------------------------------------------------------------------------------------------ transactions
    def transaction(self, message: str, *, t: int | None = None, author: str = "learner") -> Transaction:
        if self._tx is not None:
            raise LockError("a transaction is already open on this repository")
        self._acquire()
        try:
            self._recover()
            self.refresh()
        except BaseException:
            self._release()
            raise
        self._tx = Transaction(self, message, t, author)
        return self._tx

    def commit_working_tree(self, message: str, *, t: int | None = None, author: str = "coding-agent") -> CommitResult:
        """Adopt hand edits made directly to the files (hermit-style coding-agent learner): parse the working tree,
        stage every changed entry and briefing in one transaction, validate, commit. Deleting an entry file is
        refused (retire it instead). On any error the working tree is reset to HEAD and the error raised.

        Files edited outside a transaction cannot be attributed, so the commit's git author and committer -- and
        the journal's ``author`` -- are always ``human:hand-edit`` (``HAND_EDIT_AUTHOR``); ``author`` is kept only
        as the journal's ``claimed_author``. A hand edit can therefore never pass for a learner write."""
        if self._tx is not None:
            raise LockError("a transaction is already open on this repository")
        self._acquire()
        try:
            try:
                ents, briefs = load_tree(self.root)
            except (FormatError, ValueError, UnicodeDecodeError) as exc:
                self._recover()
                raise ValidationError([f"working tree does not parse: {exc}"]) from exc
            self.refresh()
            removed = sorted(set(self.view.ids()) - set(ents))
            if removed:
                self._recover()
                raise ValidationError([f"[{i}] entry file deleted -- retire entries instead" for i in removed])
            # back to HEAD; the transaction rewrites the parsed content canonically (stray files are dropped)
            self.git.reset_hard()
            tx = Transaction(self, message, t, HAND_EDIT_AUTHOR)
            tx.claimed_author = author
            self._tx = tx
        except BaseException:
            self._release()
            raise
        try:
            for i, e in ents.items():
                old = self.view.peek(i)
                if old is None or dataclasses.asdict(old) != dataclasses.asdict(e):
                    tx.put(e)
            for p in sorted(set(briefs) | set(self.view.briefings())):
                if briefs.get(p, "") != self.view.briefing(p):
                    tx.set_briefing(p, briefs.get(p, ""))
            return tx.commit()
        except BaseException:
            if tx.state == "open":
                tx.rollback()
            self._acquire()
            try:
                self._recover()
            finally:
                self._release()
            raise

    def _end(self, tx: Transaction) -> None:
        if self._tx is tx:
            self._tx = None
            self._release()

    def _write_and_commit(self, tx: Transaction, changed: dict[str, Entry],
                          briefings: dict[str, str | None]) -> tuple[str, str]:
        for i, e in sorted(changed.items()):
            md, pj = entry_to_files(e)
            d = self.root / "entries" / e.kind
            d.mkdir(parents=True, exist_ok=True)
            _atomic_write(d / f"{i}.md", md)
            pp = d / f"{i}.payload.json"
            if pj is not None:
                _atomic_write(pp, pj)
            elif pp.exists():
                pp.unlink()
        for p, text in sorted(briefings.items()):
            bp = briefing_path(self.root, p)
            if text:
                bp.parent.mkdir(parents=True, exist_ok=True)
                _atomic_write(bp, text)
            elif bp.exists():
                bp.unlink()
        line = {"parent": self.view.snapshot_id, "t": tx.t, "author": tx.author, "git_author": tx.git_author,
                "message": tx.message, "changed": sorted(changed), "briefings": sorted(briefings), "ops": tx.ops}
        if tx.claimed_author is not None:
            line["claimed_author"] = tx.claimed_author
        with open(self.root / "journal.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False, sort_keys=True, default=str) + "\n")
        msg = f"{tx.message}\n\nt: {tx.t}\nauthor: {tx.author}\nchanged: {len(changed)} entries, " \
              f"{len(briefings)} briefings"
        if tx.claimed_author is not None:
            msg += f"\nclaimed author: {tx.claimed_author}"
        with self.git.identity(*git_identity(tx.git_author)):
            sid = self.git.commit_all(msg)
        return sid, self.git.tree_of(sid)

    def _after_commit(self, sid: str, changed: dict[str, Entry], briefings: dict[str, str | None]) -> None:
        self.view._apply_changes({i: copy.deepcopy(e) for i, e in changed.items()}, briefings)
        self.view.snapshot_id = sid

    # ------------------------------------------------------------------------------------------ snapshots
    def history(self, limit: int = 50) -> list[SnapshotInfo]:
        return [SnapshotInfo(**d) for d in self.git.log(limit)]

    def tree_id(self, snapshot_id: str | None = None) -> str:
        return self.git.tree_of(snapshot_id or "HEAD")

    def view_at(self, snapshot_id: str) -> KnowledgeView:
        """Read-only view of any earlier snapshot (e.g. to test on the knowledge a window was allowed to see)."""
        sha = self.git.resolve(snapshot_id)
        files = self.git.ls_tree(sha, "entries", "briefings")
        blobs = self.git.cat_blobs(sorted({b for _, b in files}))
        texts = {p: blobs[b].decode("utf-8") for p, b in files}
        ents, briefs = parse_files(texts)
        return KnowledgeView(ents, briefs, self.config, snapshot_id=sha, embedder=self.embedder)

    def restore(self, snapshot_id: str, *, message: str | None = None, mode: str = "commit",
                author: str = RESTORE_AUTHOR) -> str:
        """Make HEAD's content exactly equal to ``snapshot_id``. Returns the resulting head.

        ``mode="commit"`` (default): a new commit (git author ``author``) whose tree equals the snapshot's; history
        is kept on the branch. Nothing is committed when HEAD's tree already equals it.
        ``mode="reset"``: when ``snapshot_id`` is an ancestor of HEAD (resuming from a checkpoint after a task was
        killed), the branch is moved back to it, so the head sha is the snapshot's own and no commit is added; the
        abandoned head is kept under ``refs/swm2/discarded/<sha>`` (``discarded_heads()``), nothing is deleted.
        The committed journal is the snapshot's, so it stays consistent with the commit chain. If the snapshot is
        not an ancestor of HEAD, this falls back to ``"commit"``. ``last_restore`` records what was done."""
        if mode not in ("commit", "reset"):
            raise ValueError(f"restore mode must be 'commit' or 'reset', not {mode!r}")
        if self._tx is not None:
            raise LockError("cannot restore while a transaction is open")
        sha = self.git.resolve(snapshot_id)
        self._acquire()
        try:
            self._recover()
            old = self.head
            info: dict[str, Any] = {"mode": mode, "from": old, "to": sha, "new_commit": False, "discarded_ref": None}
            if sha == old:
                pass
            elif mode == "reset" and self.git.is_ancestor(sha, old):
                ref = DISCARDED_REFS + old
                try:
                    self.git.update_ref(ref, old)  # keep the abandoned line reachable before moving the branch
                    self.git.reset_to(sha)
                except BaseException:
                    self._recover()
                    raise
                info["discarded_ref"] = ref
            elif self.git.tree_of(sha) != self.git.tree_of("HEAD"):
                if mode == "reset":
                    info["fallback"] = "snapshot is not an ancestor of HEAD: restore commit"
                try:
                    self.git.read_tree_reset(sha)
                    with self.git.identity(*git_identity(author)):
                        self.git.commit_all(message or f"restore snapshot {sha[:12]}")
                except BaseException:
                    self.git.run("read-tree", "--reset", "-u", "HEAD", check=False)
                    self._recover()
                    raise
                info["new_commit"] = True
            self.view = self._load_head()
            info["head"] = self.head
            self.last_restore = info
        finally:
            self._release()
        return self.head

    def rollback(self, steps: int = 1, *, mode: str = "commit") -> str:
        """Restore the state ``steps`` commits back (``mode`` as in ``restore``)."""
        return self.restore(self.git.resolve(f"HEAD~{int(steps)}"), message=f"rollback {steps} commit(s)", mode=mode)

    def discarded_heads(self) -> list[str]:
        """Heads abandoned by ``restore(..., mode="reset")`` (still in git under ``refs/swm2/discarded/``)."""
        return sorted(sha for _ref, sha in self.git.refs(DISCARDED_REFS))

    def content_digest(self, snapshot_id: str | None = None) -> str:
        """SHA-256 of a snapshot's knowledge content (default HEAD), stable across runs and processes.

        Covers every tracked file (entries, payload sidecars, briefings, repo.json, KNOWLEDGE.md, ...) except
        ``journal.jsonl``. The journal is the only tracked file that depends on wall-clock time: its lines carry
        parent commit ids, which hash commit dates. Commit metadata (dates, authors, messages, parents) is not in
        a tree at all. Ticks (``t``, ``first_seen_t``, ...) are logical time and are content. So two runs that
        write the same knowledge get the same digest even though their head and tree ids differ. Read from the
        committed objects, never the working tree. Recipe: sha256 over ``swm2.knowledge.content/1\\n`` then, per
        file sorted by path, ``<path>\\0<sha256 of its bytes>\\n``."""
        sha = self.git.resolve(snapshot_id or "HEAD")
        tree = self.git.tree_of(sha)
        if tree in self._digests:
            return self._digests[tree]
        files = sorted((p, b) for p, b in self.git.ls_tree(sha) if p not in CONTENT_DIGEST_EXCLUDES)
        blobs = self.git.cat_blobs(sorted({b for _, b in files}))
        h = hashlib.sha256((CONTENT_DIGEST_VERSION + "\n").encode())
        for path, b in files:
            h.update(path.encode("utf-8") + b"\0" + hashlib.sha256(blobs[b]).hexdigest().encode() + b"\n")
        self._digests[tree] = h.hexdigest()
        return self._digests[tree]

    def diff(self, a: str, b: str = "HEAD") -> dict[str, list[str]]:
        """Entry ids added / modified / removed between two snapshots."""
        out: dict[str, list[str]] = {"added": [], "modified": [], "removed": [], "briefings": []}
        for st, path in self.git.changed_paths(self.git.resolve(a), self.git.resolve(b)):
            if path.startswith("briefings/"):
                out["briefings"].append(path)
                continue
            if not path.startswith("entries/") or not path.endswith(".md"):
                continue
            i = Path(path).name[:-3]
            out[{"A": "added", "M": "modified", "D": "removed"}.get(st, "modified")].append(i)
        return {k: sorted(set(v)) for k, v in out.items()}

    def journal(self, limit: int | None = None) -> list[dict[str, Any]]:
        lines = (self.root / "journal.jsonl").read_text(encoding="utf-8").splitlines()
        if limit is not None:
            lines = lines[-limit:]
        return [json.loads(x) for x in lines if x.strip()]

    # ------------------------------------------------------------------------------------------ read shortcuts
    def get(self, entry_id: str) -> Entry:
        return self.view.get(entry_id)

    def __contains__(self, entry_id: str) -> bool:
        return entry_id in self.view

    def __len__(self) -> int:
        return len(self.view)

    def search(self, *a: Any, **kw: Any):
        return self.view.search(*a, **kw)

    def read(self, entry_id: str, **kw: Any) -> str:
        return self.view.read(entry_id, **kw)

    def recall(self, *a: Any, **kw: Any):
        return self.view.recall(*a, **kw)

    def package(self, *a: Any, **kw: Any):
        return self.view.package(*a, **kw)

    def docket(self, *a: Any, **kw: Any):
        return self.view.docket(*a, **kw)

    def stats(self) -> dict[str, Any]:
        return self.view.stats()


# ================================================================================================ authorship
def commit_author_class(name: str, email: str) -> str:
    """Author class of one commit: the ``<class>`` of a ``<class>:<detail>`` name written by this package
    (synthetic domain), ``unattributed`` for the legacy fixed identity, ``external`` for anything else (a commit
    made outside this package, e.g. by a person running git directly)."""
    if email.endswith("@" + AUTHOR_EMAIL_DOMAIN):
        return author_class(name)
    if (name, email) == IDENTITY:
        return "unattributed"
    return "external"


def authorship_report(repo: "Repository", rev: str = "HEAD") -> dict[str, Any]:
    """Commits reachable from ``rev`` by author class, and the current content by the class of its writer.

    * ``commits``, ``by_class`` / ``by_author`` (counts), ``shas_by_class`` (newest first);
    * ``human_commits``: commits of class ``human`` (hand edits) or ``external`` (made outside this package);
    * ``unattributed_commits``: legacy commits under the old fixed identity (writer unknown);
    * ``committer_mismatch``: commits whose committer differs from the author;
    * ``content_by_class``: entry and briefing files at ``rev`` (``*.md``, ``*.payload.json``) counted by the class
      of the oldest commit that wrote that exact file content at that path (a restore commit that brings back
      older content does not become its author); ``human_content``: those paths written by a human class;
    * ``no_human_commits`` / ``no_human_content``: the criterion-A checks.
    """
    git = repo.git
    sha = git.resolve(rev)
    commits = git.log_identities(sha)
    by_class: dict[str, int] = {}
    by_author: dict[str, int] = {}
    shas: dict[str, list[str]] = {}
    cls_of: dict[str, str] = {}
    mismatch = []
    for c in commits:
        k = commit_author_class(c["author"], c["email"])
        cls_of[c["sha"]] = k
        by_class[k] = by_class.get(k, 0) + 1
        by_author[c["author"]] = by_author.get(c["author"], 0) + 1
        shas.setdefault(k, []).append(c["sha"])
        if (c["committer"], c["committer_email"]) != (c["author"], c["email"]):
            mismatch.append(c["sha"])
    first = git.first_writers(sha, "entries", "briefings")
    content: dict[str, int] = {}
    human_paths = []
    n_files = 0
    for path, blob in git.ls_tree(sha, "entries", "briefings"):
        if not (path.endswith(".md") or path.endswith(".payload.json")):
            continue
        n_files += 1
        k = cls_of.get(first.get((path, blob), ""), "unknown")
        content[k] = content.get(k, 0) + 1
        if k in HUMAN_CLASSES:
            human_paths.append(path)
    human = [c["sha"] for c in commits if cls_of[c["sha"]] in HUMAN_CLASSES]
    return {"rev": sha, "commits": len(commits), "by_class": dict(sorted(by_class.items())),
            "by_author": dict(sorted(by_author.items())), "shas_by_class": dict(sorted(shas.items())),
            "human_commits": human, "unattributed_commits": by_class.get("unattributed", 0),
            "committer_mismatch": mismatch, "content_files": n_files, "content_by_class": dict(sorted(content.items())),
            "human_content": sorted(human_paths), "no_human_commits": not human, "no_human_content": not human_paths}


# ================================================================================================ files
def briefing_path(root: Path, scope: str) -> Path:
    p = norm_path(scope)
    return root / "briefings" / ("_global.md" if p == "" else f"{p}.md")


def _atomic_write(path: Path, text: str) -> None:
    # durability comes from the git commit (core.fsync=committed); the rename keeps each file whole
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(text.encode("utf-8"))
    os.replace(tmp, path)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def parse_files(texts: Mapping[str, str]) -> tuple[dict[str, Entry], dict[str, str]]:
    """Parse repository-relative ``{path: text}`` (entries/ and briefings/) into entries and briefings."""
    ents: dict[str, Entry] = {}
    briefs: dict[str, str] = {}
    for path, text in sorted(texts.items()):
        parts = path.split("/")
        if parts[0] == "entries" and len(parts) == 3 and path.endswith(".md"):
            kind, name = parts[1], parts[2][:-3]
            pj = texts.get(f"entries/{kind}/{name}.payload.json")
            e = entry_from_files(text, pj, where=path)
            if e.id != name or e.kind != kind:
                raise FormatError(f"{path}: id/kind in the header ({e.id}/{e.kind}) do not match the path")
            if e.id in ents:
                raise FormatError(f"{path}: duplicate id {e.id!r}")
            ents[e.id] = e
        elif parts[0] == "briefings" and path.endswith(".md"):
            rel = "/".join(parts[1:])[:-3]
            briefs["" if rel == "_global" else rel] = text
    return ents, briefs


def load_tree(root: Path) -> tuple[dict[str, Entry], dict[str, str]]:
    texts: dict[str, str] = {}
    for sub in ("entries", "briefings"):
        base = root / sub
        if not base.is_dir():
            continue
        for dirpath, _dirs, files in os.walk(base):
            for fn in files:
                if fn.endswith(".md") or fn.endswith(".payload.json"):
                    full = Path(dirpath) / fn
                    texts[full.relative_to(root).as_posix()] = full.read_bytes().decode("utf-8")
    return parse_files(texts)
