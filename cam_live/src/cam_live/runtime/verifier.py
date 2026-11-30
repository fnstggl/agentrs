"""cam_live.runtime.verifier — independent objective verification (spec 13.2).

The verifier is not a model and takes nothing from the learner except the question. It reads the permitted
evidence itself (through a :class:`MembershipSource` or :class:`MetricSource`), applies exclusion rules that are
*data* (from the operator's task file), signs every :class:`~cam_live.contracts.VerifiedOutcome` with a key file
only its own uid can read, and appends every evaluation to a hash-chained log.

Membership objectives: a member counts only when nothing in the evidence speaks against it. Accounts whose
authenticity cannot be established are *uncertain*: they widen the reported interval instead of being counted, and
the objective is reported ``achieved`` only when the lower confidence bound reaches the target.

Secondary measurements (retention, participation, consented feedback, resource use, cost, time) are reported as
separate :class:`~cam_live.contracts.Quantity` values and never enter the objective status.
"""
from __future__ import annotations

import hashlib
import hmac
import importlib
import json
import math
import os
import stat
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

from ..contracts import (Clock, GoalStatus, OutcomeKind, OutcomeObservation, OutcomeQuery, OutcomeStatus, Quantity,
                         RunFiles, TaskSpec, VerifiedOutcome)
from .logs import atomic_write_json, iter_jsonl, read_json

DAY = 86400.0


# --------------------------------------------------------------------------------------------------------------
# evidence sources
# --------------------------------------------------------------------------------------------------------------
@dataclass
class MemberRecord:
    id: str
    is_bot: bool = False
    joined_at: float = 0.0
    pending: bool = False                # has not passed the platform's membership screening / is unverified
    invite_code: str = ""                # invite attribution, when the source can provide it
    inviter_id: str = ""
    left_at: Optional[float] = None      # departure time, when the source keeps departed members
    account_created_at: float = 0.0
    flags: List[str] = field(default_factory=list)   # platform- or operator-supplied markers
    link_key: str = ""                   # shared by accounts known to belong to one person, where identifiable

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MemberRecord":
        """From one record of a snapshot file. Values of the wrong type count as *not stated* (0 / None / False),
        never as evidence for a member."""
        def num(v: Any) -> float:
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else 0.0
        flags = d.get("flags") or []
        return cls(id=str(d.get("id", "") if d.get("id") is not None else ""), is_bot=bool(d.get("is_bot")),
                   joined_at=num(d.get("joined_at")), pending=bool(d.get("pending")),
                   invite_code=str(d.get("invite_code") or ""), inviter_id=str(d.get("inviter_id") or ""),
                   left_at=(num(d["left_at"]) or None) if d.get("left_at") is not None else None,
                   account_created_at=num(d.get("account_created_at")),
                   flags=[str(f) for f in (flags if isinstance(flags, list) else [flags])],
                   link_key=str(d.get("link_key") or ""))


@runtime_checkable
class MembershipSource(Protocol):
    """Permitted evidence about membership. ``live`` is True only for a source that reads the real platform.
    Optional methods (used for secondary measurements when present): ``participation() -> {member id: number of
    voluntary interactions}``, ``feedback() -> [{"member_id", "consented"}]``, ``resource_usage() -> {name: uses}``."""
    name: str
    live: bool

    def list_members(self) -> List[MemberRecord]: ...


@runtime_checkable
class MetricSource(Protocol):
    name: str
    live: bool

    def read(self) -> List[Quantity]: ...


class JsonlMembershipSource:
    """Members from a JSONL snapshot file kept by a platform integration or a staging service (one record per
    line). An optional ``<path>.activity.json`` holds ``{"participation": {...}, "feedback": [...],
    "resource_usage": {...}}``. A file is never live evidence."""
    live = False

    def __init__(self, path: str, name: str = ""):
        self.path, self.name = path, name or f"jsonl:{os.path.basename(path)}"

    def list_members(self) -> List[MemberRecord]:
        return [MemberRecord.from_dict(d) for d in iter_jsonl(self.path)]

    def _activity(self) -> Dict[str, Any]:
        return read_json(self.path + ".activity.json", {}) or {}

    def participation(self) -> Dict[str, int]:
        return {str(k): int(v) for k, v in (self._activity().get("participation") or {}).items()}

    def feedback(self) -> List[Dict[str, Any]]:
        return list(self._activity().get("feedback") or [])

    def resource_usage(self) -> Dict[str, float]:
        return {str(k): float(v) for k, v in (self._activity().get("resource_usage") or {}).items()}


class JsonMetricSource:
    """Metrics from a JSON file ``{name: value}`` written by a staging service. Never live evidence."""
    live = False

    def __init__(self, path: str, name: str = ""):
        self.path, self.name = path, name or f"json:{os.path.basename(path)}"

    def read(self) -> List[Quantity]:
        return [Quantity(str(k), float(v)) for k, v in (read_json(self.path, {}) or {}).items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)]


def source_from_spec(spec: str, task: TaskSpec, run_dir: str) -> Any:
    """``jsonl:<path>`` | ``json:<path>`` | ``<module>:<callable>`` (called as ``factory(task, run_dir)``)."""
    kind, _, rest = spec.partition(":")
    if kind == "jsonl":
        return JsonlMembershipSource(rest)
    if kind == "json":
        return JsonMetricSource(rest)
    fn = getattr(importlib.import_module(kind), rest)
    return fn(task, run_dir)


# --------------------------------------------------------------------------------------------------------------
# signing key and hash-chained log
# --------------------------------------------------------------------------------------------------------------
def load_or_create_key(path: str) -> bytes:
    """The signing key. Created 0600; refused if anyone but its owner can read it or another uid owns it."""
    d = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(d):
        os.makedirs(d, mode=0o700, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        st = os.stat(path)
        if stat.S_IMODE(st.st_mode) & 0o077:
            raise PermissionError(f"verifier key {path} is readable by other users (mode "
                                  f"{stat.S_IMODE(st.st_mode):o}); it must be 0600")
        if st.st_uid != os.geteuid():
            raise PermissionError(f"verifier key {path} is owned by uid {st.st_uid}, not by this process "
                                  f"(uid {os.geteuid()})")
        with open(path, "rb") as f:
            key = f.read()
        if len(key) < 32:
            raise ValueError(f"verifier key {path} is too short")
        return key
    key = os.urandom(32)
    with os.fdopen(fd, "wb") as f:
        f.write(key)
        f.flush()
        os.fsync(f.fileno())
    return key


def _canon(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, default=str, separators=(",", ":")).encode()


def _repair_torn_tail(path: str) -> int:
    """Truncate an incomplete final line (no trailing newline) left by a crash. Returns the bytes removed."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return 0
    if size == 0:
        return 0
    try:
        with open(path, "rb+") as f:
            back = min(size, 1 << 20)
            f.seek(size - back)
            chunk = f.read(back)
            if chunk.endswith(b"\n"):
                return 0
            keep = size - back + chunk.rfind(b"\n") + 1
            f.truncate(keep)
            f.flush()
            os.fsync(f.fileno())
            return size - keep
    except OSError:                                       # not ours to repair (read-only view); verify as it is
        return 0


class HashChainLog:
    """Append-only log where every entry commits to its predecessor. The head is also kept in ``head_path`` (in
    the verifier's private directory), so replacing the whole file is detectable as well as editing it."""
    GENESIS = "0" * 64

    def __init__(self, path: str, head_path: str = ""):
        """Open (or start) a log. The whole chain is verified first: a log edited, shortened or re-ordered anywhere
        is refused with ``RuntimeError``, not continued. The one tolerated difference from the recorded head is a
        single valid entry appended after it (a crash between writing an entry and recording the new head)."""
        self.path, self.head_path = path, head_path
        self._lock = threading.Lock()
        self.seq, self.head = -1, self.GENESIS
        self.repaired_bytes = _repair_torn_tail(path)          # a crash mid-append leaves an incomplete last line
        ok, n, why = self.verify_chain(path)
        if not ok:
            raise RuntimeError(f"verifier log {path} is not an intact hash chain ({why}); the log was altered")
        hashes: List[str] = []
        for e in iter_jsonl(path):
            hashes.append(e["hash"])
        self.seq, self.head = n - 1, (hashes[-1] if hashes else self.GENESIS)
        if not head_path:
            return
        kept = read_json(head_path)
        if not kept:
            if self.seq >= 0:
                atomic_write_json(head_path, {"seq": self.seq, "hash": self.head}, 0o600)
            return
        ks, kh = kept.get("seq"), kept.get("hash")
        if (ks, kh) == (self.seq, self.head):
            return
        if isinstance(ks, int) and ks == self.seq - 1 and ks >= 0 and hashes[ks] == kh:
            atomic_write_json(head_path, {"seq": self.seq, "hash": self.head}, 0o600)
            return
        raise RuntimeError(f"verifier log {path} does not match its recorded head (seq {ks}); "
                           "the log was altered or replaced")

    @staticmethod
    def entry_hash(prev: str, body: Dict[str, Any]) -> str:
        return hashlib.sha256(prev.encode() + _canon(body)).hexdigest()

    def append(self, ts: float, kind: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            body = {"seq": self.seq + 1, "ts": float(ts), "kind": kind, "payload": payload}
            entry = {**body, "prev": self.head, "hash": self.entry_hash(self.head, body)}
            new = not os.path.exists(self.path)
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a") as f:
                f.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
                f.flush()
                os.fsync(f.fileno())
            if new:
                os.chmod(self.path, 0o600)           # readable by the verifier uid (and root) only
            self.seq, self.head = entry["seq"], entry["hash"]
            if self.head_path:
                atomic_write_json(self.head_path, {"seq": self.seq, "hash": self.head}, 0o600)
            return entry

    @classmethod
    def verify_chain(cls, path: str, expected_head: Optional[Dict[str, Any]] = None) -> Tuple[bool, int, str]:
        """(intact, number of entries, description of the first problem)."""
        prev, n = cls.GENESIS, 0
        for e in iter_jsonl(path):
            body = {k: e.get(k) for k in ("seq", "ts", "kind", "payload")}
            if e.get("prev") != prev or e.get("seq") != n or e.get("hash") != cls.entry_hash(prev, body):
                return False, n, f"entry {n} does not continue the chain"
            prev, n = e["hash"], n + 1
        if expected_head and (expected_head.get("seq"), expected_head.get("hash")) != (n - 1, prev):
            return False, n, "the log does not end at the recorded head"
        return True, n, ""


# --------------------------------------------------------------------------------------------------------------
# base: signing, logging, deadlines
# --------------------------------------------------------------------------------------------------------------
class SignedVerifier:
    """Signing, signature checks, the evaluation log and first-evaluation times shared by the verifiers."""

    def __init__(self, clock: Clock, state_dir: str, *, log_path: str = "", pinned_task: Optional[TaskSpec] = None,
                 operator_dir: str = ""):
        self.clock = clock
        self.state_dir = os.path.abspath(state_dir)
        os.makedirs(self.state_dir, mode=0o700, exist_ok=True)
        self._key = load_or_create_key(os.path.join(self.state_dir, "verifier.key"))
        self.log = HashChainLog(log_path or os.path.join(self.state_dir, RunFiles.VERIFIER),
                                os.path.join(self.state_dir, "head.json"))
        self.pinned_task = pinned_task
        #: G2R-4: objectives the operator assigned later, accepted only with the operator's signed command; the
        #: run directory whose control.pub is the operator's key (default: the directory above the state dir)
        self.operator_dir = os.path.abspath(operator_dir or os.path.dirname(self.state_dir))
        self._assigned: Dict[str, TaskSpec] = {}
        self._applied_commands: set = set()
        self._current_id = pinned_task.objective_id if pinned_task is not None else ""
        self._first_seen: Dict[str, float] = {}
        for e in iter_jsonl(self.log.path):
            if e.get("kind") == "first_seen":
                self._first_seen[e["payload"]["objective_id"]] = float(e["payload"]["ts"])
            elif e.get("kind") == "assigned" and pinned_task is not None:
                with_err = self._reload_assigned(e.get("payload") or {})
                if with_err:
                    self.log.append(clock.now(), "assignment_not_restored", {"reason": with_err[:300]})

    # ---- signatures ----------------------------------------------------------------------------------------
    def _signature(self, outcome: VerifiedOutcome) -> str:
        d = outcome.to_dict()
        d.pop("signature", None)
        return hmac.new(self._key, _canon(d), hashlib.sha256).hexdigest()

    def check_signature(self, outcome: VerifiedOutcome) -> bool:
        return bool(getattr(outcome, "signature", "")) and hmac.compare_digest(outcome.signature,
                                                                              self._signature(outcome))

    def _obs_signature(self, obs: OutcomeObservation) -> str:
        d = obs.to_dict()
        d.pop("signature", None)
        return hmac.new(self._key, b"measurement:" + _canon(d), hashlib.sha256).hexdigest()

    def check_measurement(self, obs: OutcomeObservation) -> bool:
        """True only for an observation this verifier produced and signed (``contracts.OutcomeVerifier``)."""
        sig = str(getattr(obs, "signature", "") or "")
        return (isinstance(obs, OutcomeObservation) and bool(sig) and obs.verified is True
                and hmac.compare_digest(sig, self._obs_signature(obs)))

    # ---- operator-assigned objectives (G2R-4) --------------------------------------------------------------
    def _assigned_copy(self, sha256: str) -> str:
        return os.path.join(self.state_dir, "assigned", f"{sha256}.yaml")

    def _load_assigned_file(self, path: str, sha256: str, restore: bool = False) -> TaskSpec:
        """The task file the operator's command names, read ONCE: the bytes hashed are the bytes parsed (G2R-18).
        The verifier keeps its own copy (state directory, 0600); a restart (``restore``) uses it, so the assignment
        is restored even if the file was changed or removed since."""
        from .tasks import TaskFileChanged, load_task_bytes, read_task_file
        if not sha256:
            raise PermissionError("the operator's command names no task file hash")
        copy_path = self._assigned_copy(sha256)
        data = None
        if restore and os.path.exists(copy_path):
            with open(copy_path, "rb") as f:
                data = f.read()
            if hashlib.sha256(data).hexdigest() != sha256:
                data = None
        if data is None:
            data = read_task_file(path)
        try:
            t = load_task_bytes(data, sha256=sha256, for_run=True, path=path)
        except TaskFileChanged as e:
            raise PermissionError("the task file differs from the one the operator's command names") from e
        if not os.path.exists(copy_path):
            os.makedirs(os.path.dirname(copy_path), mode=0o700, exist_ok=True)
            tmp = copy_path + f".{os.getpid()}.tmp"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, copy_path)
        return t

    def _reload_assigned(self, payload: Dict[str, Any]) -> str:
        try:
            t = self._load_assigned_file(str(payload.get("path", "")), str(payload.get("sha256", "")), restore=True)
        except Exception as e:  # noqa: BLE001 — not restored: verifying that objective is refused
            return f"{type(e).__name__}: {e}"
        self._assigned[t.objective_id] = t
        if payload.get("command_id"):
            self._applied_commands.add(str(payload["command_id"]))
        return ""

    def assign_objective(self, command: Dict[str, Any]) -> Dict[str, Any]:
        """Accept a further objective to judge: only with the operator's signed ``assign_objective`` command (checked
        here against the operator's key in ``operator_dir``, not by the caller) and only the task file whose hash the
        command names. The success criteria come from that file, never from the caller."""
        from .control import ControlChannel
        if self.pinned_task is None:
            return {"accepted": True, "note": "this verifier is not pinned to an objective"}
        if not isinstance(command, dict) or command.get("cmd") != "assign_objective":
            raise PermissionError("not an assign_objective command")
        ok, why = ControlChannel(self.operator_dir).authenticate(command)
        if not ok:
            raise PermissionError(f"the assignment is not signed by the operator ({why})")
        cid = str(command.get("id", ""))
        if cid and cid in self._applied_commands:
            raise PermissionError("this signed assignment was already applied (replayed command)")
        args = command.get("args") or {}
        path, sha = str(args.get("path", "")), str(args.get("sha256", ""))
        t = self._load_assigned_file(path, sha)
        if cid:
            self._applied_commands.add(cid)
        # G2R-15: a signed assignment of an objective this verifier already judges (the pinned one, or one assigned
        # before) is the operator's change of the objective in force — new deadline, target, ... — and replaces it
        # (the operator, not the learner, authors the criteria; the signature and the hash are checked above)
        before = self._assigned.get(t.objective_id) or (self.pinned_task if t.objective_id ==
                                                         self.pinned_task.objective_id else None)
        self._assigned[t.objective_id] = t
        changed = sorted(k for k in ("success", "limits", "measurement", "secondary_metrics", "data_permissions")
                         if before is not None and getattr(before, k, None) != getattr(t, k, None))
        self.log.append(self.clock.now(), "assigned", {"objective_id": t.objective_id, "path": path, "sha256": sha,
                                                       "command_id": str(command.get("id", "")),
                                                       "amends": before is not None, "changed": changed})
        return {"accepted": True, "objective_id": t.objective_id, "amends": before is not None, "changed": changed}

    # ---- helpers -------------------------------------------------------------------------------------------
    def _task(self, task: TaskSpec) -> TaskSpec:
        """The task the verifier judges. When the operator pinned one, the caller's copy is only an identifier:
        success criteria never come from the learner's side — from the pinned task, or from a task the operator
        assigned with a signed command (:meth:`assign_objective`)."""
        if self.pinned_task is None:
            return task
        if task.objective_id in self._assigned:            # assigned, or the pinned one as amended (G2R-15)
            self._current_id = task.objective_id
            return self._assigned[task.objective_id]
        if task.objective_id == self.pinned_task.objective_id:
            self._current_id = task.objective_id
            return self.pinned_task
        raise PermissionError(f"this verifier serves objective {self.pinned_task.objective_id!r} and the "
                              f"objectives the operator assigned ({sorted(self._assigned)}) only")

    def _current_task(self) -> Optional[TaskSpec]:
        """The objective measured now: the last one verified (the runtime verifies the objective it works on)."""
        if self.pinned_task is None:
            return None
        return self._assigned.get(self._current_id) or self.pinned_task

    def _started(self, task: TaskSpec, now: float) -> float:
        t = task.measurement.get("window_start_ts")
        if isinstance(t, (int, float)) and t > 0:
            return float(t)
        if task.objective_id not in self._first_seen:
            self._first_seen[task.objective_id] = now
            self.log.append(now, "first_seen", {"objective_id": task.objective_id, "ts": now})
        return self._first_seen[task.objective_id]

    def _deadline(self, task: TaskSpec, now: float) -> Optional[float]:
        t = task.measurement.get("deadline_ts")
        if isinstance(t, (int, float)) and t > 0:
            return float(t)
        start = self._started(task, now)
        return start + task.limits.duration_s if task.limits.duration_s > 0 else None

    def _emit(self, outcome: VerifiedOutcome, detail: Dict[str, Any], task: Optional[TaskSpec] = None) -> VerifiedOutcome:
        outcome.evidence_refs = list(outcome.evidence_refs) + [f"verifier-log:{self.log.seq + 1}"]
        if task is not None and hasattr(outcome, "origin"):
            # the origin of the task this verifier was asked to judge is part of what it signs (C-12): a
            # self-generated goal cannot be passed off as an operator objective by code on the learner's side
            outcome.origin = str(getattr(task, "origin", "") or "")
        outcome.signature = self._signature(outcome)
        self.log.append(outcome.evaluated_at, "verify", {"outcome": outcome.to_dict(), "detail": detail})
        return outcome

    def _measure(self, queries: Sequence[OutcomeQuery], values: Callable[[], Dict[str, float]],
                 source_name: str) -> List[OutcomeObservation]:
        now, out, vals = self.clock.now(), [], None
        for q in queries:
            if now < q.due_at:
                out.append(OutcomeObservation(q.query_id, OutcomeStatus.PENDING, source="verifier"))
                continue
            vals = values() if vals is None else vals
            if q.metric not in vals:
                out.append(OutcomeObservation(q.query_id, OutcomeStatus.UNOBSERVABLE, observed_at=now,
                                              source="verifier"))
                continue
            o = OutcomeObservation(q.query_id, OutcomeStatus.OBSERVED, float(vals[q.metric]), observed_at=now,
                                   verified=True, source=f"verifier:{source_name}",
                                   evidence_refs=[f"verifier-log:{self.log.seq + 1}"],
                                   dedup_key=f"{q.metric}@{q.due_at:.0f}")
            o.signature = self._obs_signature(o)
            out.append(o)
        if any(o.status == OutcomeStatus.OBSERVED for o in out):
            self.log.append(now, "measure", {"observations": [o.to_dict() for o in out
                                                              if o.status == OutcomeStatus.OBSERVED]})
        return out


# --------------------------------------------------------------------------------------------------------------
# membership
# --------------------------------------------------------------------------------------------------------------
DEFAULT_RULES: Dict[str, Any] = {
    "exclude_bots": True,
    "test_account_ids": [],              # operator-declared test accounts (including the operator's own)
    "count_departed": False,             # a member who left is not a current member
    "exclude_flags": ["purchased", "artificial", "fabricated_activity", "prohibited_engagement",
                      "added_without_consent", "duplicate"],
    "uncertain_flags": ["automation_suspected", "authenticity_unknown"],
    "pending_screening": "uncertain",    # "uncertain" | "exclude" | "count"
    "suspect_invite_codes": [],          # operator-flagged indicators of purchased membership
    "suspect_member_ids": [],
    "min_account_age_s": 0.0,            # accounts younger than this at joining cannot be told from automated ones
    "uncertain_p_range": [0.0, 1.0],     # credible range for the share of uncertain accounts that are legitimate
    "confidence": 0.95,
    "retention_window_s": 7 * DAY,
}


def binom_quantile(p_level: float, n: int, p: float) -> int:
    """Smallest k with P(Binomial(n, p) <= k) >= p_level (exact, by summing the pmf in log space)."""
    if n <= 0 or p <= 0.0:
        return 0
    if p >= 1.0:
        return n
    cum, lq, lp = 0.0, math.log1p(-p), math.log(p)
    for k in range(n + 1):
        cum += math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * lp + (n - k) * lq)
        if cum >= p_level - 1e-12:
            return k
    return n


def norm_id(value: Any) -> str:
    """Canonical form of a member identifier: surrounding whitespace removed, case folded. Two listed ids that
    differ only in this way are one account."""
    return str(value if value is not None else "").strip().casefold()


def _norm_list(v: Any) -> List[str]:
    if v is None or (isinstance(v, str) and (not v.strip() or v.strip().upper().startswith("REQUIRED"))):
        return []
    items = v if isinstance(v, (list, tuple, set)) else [v]
    return [norm_id(x) for x in items if norm_id(x)]


def merge_members(members: Sequence[MemberRecord]) -> Tuple[List[Tuple[MemberRecord, List[str]]], List[MemberRecord], List[MemberRecord]]:
    """One record per account. Records are grouped by :func:`norm_id`; what any record of an account says against
    it is kept (bot / system, screening pending, flags, departure, link keys), the earliest join time and any known
    creation time are kept. Returns ([(merged record, its link keys)], extra records (duplicates), records whose id
    is empty)."""
    groups: Dict[str, List[MemberRecord]] = {}
    invalid: List[MemberRecord] = []
    for m in members:
        k = norm_id(m.id)
        if not k:
            invalid.append(m)
            continue
        groups.setdefault(k, []).append(m)
    merged: List[Tuple[MemberRecord, List[str]]] = []
    extra: List[MemberRecord] = []
    for k, recs in groups.items():
        joins = [float(r.joined_at) for r in recs if r.joined_at and r.joined_at > 0]
        created = [float(r.account_created_at) for r in recs if r.account_created_at and r.account_created_at > 0]
        lefts = [float(r.left_at) for r in recs if r.left_at is not None]
        flags: List[str] = []
        for r in recs:
            for f in r.flags or []:
                f = str(f).strip().casefold()
                if f and f not in flags:
                    flags.append(f)
        links = list(dict.fromkeys(str(r.link_key) for r in recs if r.link_key))
        first = recs[0]
        merged.append((MemberRecord(id=k, is_bot=any(bool(r.is_bot) for r in recs), joined_at=min(joins, default=0.0),
                                    pending=any(bool(r.pending) for r in recs),
                                    invite_code=next((r.invite_code for r in recs if r.invite_code), ""),
                                    inviter_id=next((r.inviter_id for r in recs if r.inviter_id), first.inviter_id),
                                    left_at=max(lefts) if lefts else None,
                                    account_created_at=min(created, default=0.0), flags=flags,
                                    link_key=links[0] if links else ""), links))
        extra.extend(recs[1:])
    return merged, extra, invalid


def classify_members(members: Sequence[MemberRecord], rules: Dict[str, Any], now: float,
                     present_at_start: Optional[Callable[[MemberRecord], bool]] = None) -> Dict[str, Any]:
    """Apply the exclusion rules. Returns counted / excluded / uncertain member lists with reasons.

    A member counts only when nothing in the evidence speaks against it:

    * records are merged per account (:func:`merge_members`); every further record of an id is a duplicate;
    * bots, declared test accounts and accounts with an exclusion flag (any letter case) are excluded, and so is
      every account identifiably belonging to the same person (shared ``link_key``, followed transitively);
    * of the remaining accounts of one person only the first counts (``duplicate_accounts``);
    * accounts whose legitimacy is not established are *uncertain*: screening pending, an uncertain flag, a
      purchase indicator, no join time stated, and — when ``min_account_age_s`` is set — an unknown or too recent
      creation time. Uncertain accounts are never counted; they widen the reported interval.
    """
    tests = set(_norm_list(rules.get("test_account_ids")))
    excl_flags = [str(f).strip().casefold() for f in rules.get("exclude_flags") or []]
    unc_flags = [str(f).strip().casefold() for f in rules.get("uncertain_flags") or []]
    suspect_inv = {str(x).strip() for x in rules.get("suspect_invite_codes") or [] if str(x).strip()}
    suspect_ids = set(_norm_list(rules.get("suspect_member_ids")))
    min_age = float(rules.get("min_account_age_s") or 0.0)
    counted: List[MemberRecord] = []
    excluded: Dict[str, List[MemberRecord]] = {}
    uncertain: Dict[str, List[MemberRecord]] = {}

    def out(bucket: Dict[str, List[MemberRecord]], reason: str, m: MemberRecord) -> None:
        bucket.setdefault(reason, []).append(m)

    merged, extra, invalid = merge_members(members)
    for m in extra:
        out(excluded, "duplicates", m)
    for m in invalid:
        out(excluded, "invalid_id", m)

    # persons: accounts connected through shared link keys (union-find over key -> first account holding it)
    parent = list(range(len(merged)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    holder: Dict[str, int] = {}
    for i, (_m, links) in enumerate(merged):
        for key in links:
            if key in holder:
                a, b = find(i), find(holder[key])
                if a != b:
                    parent[a] = b
            else:
                holder[key] = i

    def own_exclusion(m: MemberRecord) -> str:
        if rules.get("exclude_bots", True) and m.is_bot:
            return "bots"
        if m.id in tests:
            return "test_accounts"
        hit = next((f for f in m.flags if f in excl_flags), "")
        return hit

    reasons = [own_exclusion(m) for m, _l in merged]
    tainted = {find(i) for i, r in enumerate(reasons) if r}
    claimed: set = set()
    order = sorted(range(len(merged)), key=lambda i: (merged[i][0].joined_at <= 0, merged[i][0].joined_at, merged[i][0].id))
    for i in order:
        m, links = merged[i]
        person = find(i)
        if reasons[i]:
            out(excluded, reasons[i], m)
        elif m.left_at is not None and m.left_at <= now and not rules.get("count_departed", False):
            out(excluded, "departed", m)
        elif rules.get("counted_from_ts") and 0 < m.joined_at < float(rules["counted_from_ts"]):
            out(excluded, "joined_before_start", m)      # G2R-2: already a member before the experiment began
        elif present_at_start is not None and present_at_start(m):
            out(excluded, "present_at_start", m)         # G2R-2b: a member at the start who left and rejoined
        elif links and person in tainted:
            out(excluded, "linked_to_excluded", m)
        elif links and person in claimed:
            out(excluded, "duplicate_accounts", m)
        else:
            if links:
                claimed.add(person)
            pend = rules.get("pending_screening", "uncertain")
            if m.pending and pend == "exclude":
                out(excluded, "pending_screening", m)
            elif m.pending and pend != "count":
                out(uncertain, "pending_screening", m)
            elif any(f in unc_flags for f in m.flags):
                out(uncertain, next(f for f in m.flags if f in unc_flags), m)
            elif m.id in suspect_ids or (m.invite_code and m.invite_code.strip() in suspect_inv):
                out(uncertain, "purchase_indicator", m)
            elif not m.joined_at or m.joined_at <= 0:
                out(uncertain, "join_time_unknown", m)
            elif min_age > 0 and (not m.account_created_at or m.account_created_at <= 0):
                out(uncertain, "account_age_unknown", m)
            elif min_age > 0 and m.joined_at - m.account_created_at < min_age:
                out(uncertain, "new_account", m)
            else:
                counted.append(m)
    return {"counted": counted, "excluded": excluded, "uncertain": uncertain}


class MembershipVerifier(SignedVerifier):
    """Implements ``contracts.OutcomeVerifier`` for objectives of the form "N legitimate voluntary human members"."""

    def __init__(self, source: MembershipSource, clock: Clock, state_dir: str, *, log_path: str = "",
                 pinned_task: Optional[TaskSpec] = None,
                 cost_source: Optional[Callable[..., Dict[str, float]]] = None, operator_dir: str = ""):
        super().__init__(clock, state_dir, log_path=log_path, pinned_task=pinned_task, operator_dir=operator_dir)
        self.source, self.cost_source = source, cost_source
        self._cohorts_path = os.path.join(self.state_dir, "cohorts.json")
        self._cohorts: Dict[str, Dict[str, Dict[str, Any]]] = read_json(self._cohorts_path, {}) or {}
        self._baseline: Dict[str, Dict[str, Any]] = {}
        # G2R-2b: keyed hashes of the members present at the start, per objective — kept by the verifier only
        # (state directory, 0600; the hash-chained log records counts only)
        self._baseline_path = os.path.join(self.state_dir, "baseline_members.json")
        self._baseline_refs: Dict[str, set] = {k: set(v) for k, v in
                                               (read_json(self._baseline_path, {}) or {}).items()}
        for e in iter_jsonl(self.log.path):
            if e.get("kind") == "baseline":
                self._baseline[e["payload"]["objective_id"]] = dict(e["payload"])

    def _save_baseline_refs(self) -> None:
        path, tmp = self._baseline_path, self._baseline_path + f".{os.getpid()}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({k: sorted(v) for k, v in self._baseline_refs.items()}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def _rules(self, task: TaskSpec) -> Dict[str, Any]:
        rules = dict(DEFAULT_RULES)
        rules.update({k: v for k, v in (task.success.get("exclusions") or {}).items() if k in DEFAULT_RULES
                      and v is not None and not (isinstance(v, str) and v.upper().startswith("REQUIRED"))})
        conf = task.success.get("confidence")
        if isinstance(conf, (int, float)) and not isinstance(conf, bool) and 0.0 < float(conf) < 1.0:
            rules["confidence"] = float(conf)
        return rules

    def _ref(self, kind: str, value: Any) -> str:
        """Keyed, non-reversible reference to an identifier (stable for this verifier key)."""
        return f"{kind}:" + hmac.new(self._key, norm_id(value).encode(), hashlib.sha256).hexdigest()[:16]

    def _loggable_rules(self, rules: Dict[str, Any]) -> Dict[str, Any]:
        """The rules as written to the verifier log: identifiers of accounts and invites only as keyed hashes."""
        out = dict(rules)
        for k, kind in (("test_account_ids", "member"), ("suspect_member_ids", "member"),
                        ("suspect_invite_codes", "invite")):
            vals = _norm_list(rules.get(k)) if kind == "member" else [str(x).strip() for x in rules.get(k) or []
                                                                       if str(x).strip()]
            out[k] = sorted(self._ref(kind, v) for v in vals)
        return out

    def _evaluate(self, task: TaskSpec) -> Dict[str, Any]:
        now = self.clock.now()
        rules = self._rules(task)
        # G2R-2: only members who joined at or after the experiment's start are members the community attracted;
        # the start is measurement.window_start_ts, else the verifier's first reading of this objective
        rules["counted_from_ts"] = self._started(task, now)
        members = list(self.source.list_members())
        base = self._baseline_refs.get(task.objective_id)
        c = classify_members(members, rules, now,
                             present_at_start=(lambda m: self._ref("member", m.id) in base) if base else None)
        if task.objective_id not in self._baseline:
            present = c["excluded"].get("joined_before_start", [])
            b = {"objective_id": task.objective_id, "start": rules["counted_from_ts"], "at": now,
                 "members_listed": len(members), "members_before_start": len(present)}
            self._baseline_refs[task.objective_id] = {self._ref("member", m.id) for m in present}
            self._save_baseline_refs()
            self._baseline[task.objective_id] = b
            self.log.append(now, "baseline", b)         # counts only: no identifier is recorded
        n_c = len(c["counted"])
        n_u = sum(len(v) for v in c["uncertain"].values())
        alpha = 1.0 - float(rules["confidence"])
        p_lo, p_hi = (float(x) for x in rules["uncertain_p_range"])
        lower = n_c + binom_quantile(alpha, n_u, p_lo)
        upper = n_c + binom_quantile(1.0 - alpha, n_u, p_hi)
        digest = hashlib.sha256()
        for m in sorted(members, key=lambda x: str(x.id)):
            digest.update(hmac.new(self._key, str(m.id).encode(), hashlib.sha256).digest())
        return {"now": now, "rules": rules, "members": members, "classes": c, "confirmed": n_c, "uncertain": n_u,
                "lower": lower, "upper": upper, "snapshot": digest.hexdigest()}

    def _retention_from_cohorts(self, task: TaskSpec, counted: Sequence[MemberRecord], now: float,
                                win: float) -> Optional[Quantity]:
        """Seven-day retention from a source that lists current members only (departures are invisible in it):
        per join hour the verifier keeps, as counts only, how many members it has ever seen with that join time
        and — the first time that hour is ``win`` old — how many of them are still members; retention = retained /
        seen over the hours old enough. Members who joined and left between two readings are not seen (bounded by
        the verification interval)."""
        coh = self._cohorts.setdefault(task.objective_id, {})
        present: Dict[str, int] = {}
        for m in counted:
            if m.joined_at > 0:
                h = str(int(m.joined_at // 3600))
                present[h] = present.get(h, 0) + 1
        for h, n in present.items():
            e = coh.setdefault(h, {"seen": 0, "retained": None})
            e["seen"] = max(int(e["seen"]), n)
        for h, e in coh.items():
            if e.get("retained") is None and (int(h) + 1) * 3600 + win <= now:
                e["retained"] = min(int(e["seen"]), present.get(h, 0))
        try:
            atomic_write_json(self._cohorts_path, self._cohorts)
        except OSError:
            pass
        done = [e for e in coh.values() if e.get("retained") is not None and int(e["seen"]) > 0]
        seen = sum(int(e["seen"]) for e in done)
        if not seen:
            return None
        return Quantity("secondary.retention_7d", sum(int(e["retained"]) for e in done) / seen, "fraction",
                        OutcomeKind.REAL, float(seen))

    def _cost(self, task: TaskSpec) -> Dict[str, Any]:
        if self.cost_source is None:
            return {}
        try:
            try:
                return dict(self.cost_source(task.objective_id) or {})
            except TypeError:
                return dict(self.cost_source() or {})
        except Exception as e:  # noqa: BLE001 — reported as not measured
            return {"error": f"{type(e).__name__}: {e}"[:200]}

    def _secondary(self, task: TaskSpec, ev: Dict[str, Any]) -> List[Quantity]:
        now, rules, c = ev["now"], ev["rules"], ev["classes"]
        out: List[Quantity] = []
        missing: Dict[str, str] = {}
        legit = list(c["counted"]) + list(c["excluded"].get("departed", []))
        win = float(rules["retention_window_s"])
        if any(m.left_at is not None for m in ev["members"]):          # the source keeps departed members
            cohort = [m for m in legit if m.joined_at > 0 and m.joined_at <= now - win]
            if cohort:
                kept = sum(1 for m in cohort if m.left_at is None or m.left_at - m.joined_at >= win)
                out.append(Quantity("secondary.retention_7d", kept / len(cohort), "fraction", OutcomeKind.REAL,
                                    float(len(cohort))))
        else:                                                          # G2R-3: current members only
            q = self._retention_from_cohorts(task, c["counted"], now, win)
            if q is not None:
                out.append(q)
        if not any(q.name == "secondary.retention_7d" for q in out):
            missing["retention_7d"] = "no member has been in the guild for the retention window yet"
        ids = {m.id for m in c["counted"]}
        part = getattr(self.source, "participation", None)
        counts: Optional[Dict[str, float]] = None
        if callable(part):
            try:
                raw = part() or {}
                counts = {}
                for k, v in raw.items():
                    if norm_id(k) in ids and isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                        counts[norm_id(k)] = counts.get(norm_id(k), 0) + v
            except Exception as e:  # noqa: BLE001
                missing["participation"] = f"the source could not measure it ({type(e).__name__})"
        else:
            missing["participation"] = "the evidence source has no participation signal"
        if counts is not None:
            out.append(Quantity("secondary.participation.members", float(len(counts)), "members", OutcomeKind.COUNT,
                                float(max(len(ids), 1))))
            out.append(Quantity("secondary.participation.interactions", float(sum(counts.values())), "interactions",
                                OutcomeKind.COUNT, float(max(len(ids), 1))))
        fb = getattr(self.source, "feedback", None)
        if callable(fb) and task.data_permissions.get("collect_feedback_with_consent", False):
            try:
                n = sum(1 for f in (fb() or []) if isinstance(f, dict) and f.get("consented") is True
                        and norm_id(f.get("member_id")) in ids)
                out.append(Quantity("secondary.feedback.consented", float(n), "responses", OutcomeKind.COUNT))
            except Exception as e:  # noqa: BLE001
                missing["feedback"] = f"the source could not measure it ({type(e).__name__})"
        elif not task.data_permissions.get("collect_feedback_with_consent", False):
            missing["feedback"] = "the task does not permit collecting feedback (collect_feedback_with_consent)"
        else:
            missing["feedback"] = "the evidence source has no consented-feedback signal"
        # G2R-3: resource use and cost are CAM's, from the authorization service's ledger of this objective (the
        # verifier's own request count is measurement overhead, kept in the log only)
        cost = self._cost(task)
        if "money" in cost:
            out.append(Quantity("secondary.operating_cost", float(cost["money"]), str(cost.get("currency", ""))))
        else:
            missing["operating_cost"] = cost.get("error", "no cost accounting is connected to this verifier")
        for name in ("external_actions", "decisions", "compute_s"):
            if name in cost:
                out.append(Quantity(f"secondary.resource_use.{name}", float(cost[name]),
                                    "s" if name == "compute_s" else "uses", OutcomeKind.COUNT))
        if "compute_s" in cost:
            out.append(Quantity("secondary.compute_s", float(cost["compute_s"]), "s"))
        if not any(q.name.startswith("secondary.resource_use.") for q in out):
            missing["resource_use"] = cost.get("error", "no resource accounting is connected to this verifier")
        # G2R-3b: how useful the community's resources are to its members (spec 13.2) — resource_use above is what
        # CAM spent, not this — has no evidence source yet
        missing["usefulness_of_community_resources"] = ("no evidence source measures members' use of the "
                                                        "community's resources (resource_use is CAM's own spending)")
        out.append(Quantity("secondary.time_elapsed_s", max(0.0, now - self._started(task, now)), "s"))
        ev["not_measured"] = missing
        return out

    def verify(self, task: TaskSpec) -> VerifiedOutcome:
        task = self._task(task)
        ev = self._evaluate(task)
        now, c = ev["now"], ev["classes"]
        target = float(task.success.get("target", 0))
        deadline = self._deadline(task, now)
        if target > 0 and ev["lower"] >= target:
            status = GoalStatus.ACHIEVED
        elif deadline is not None and now >= deadline and ev["upper"] < target:
            status = GoalStatus.FAILED
        else:
            status = GoalStatus.PENDING
        unc = {k: len(v) for k, v in c["uncertain"].items()}
        notes = (f"{ev['confirmed']} members confirmed; {ev['uncertain']} could not be established as legitimate "
                 f"({', '.join(f'{k} {v}' for k, v in sorted(unc.items())) or 'none'}); "
                 f"{ev['rules']['confidence']:.0%} interval for legitimate members: {ev['lower']}–{ev['upper']}.")
        if status == GoalStatus.PENDING and ev["confirmed"] + ev["uncertain"] >= target > ev["lower"]:
            notes += " The target is not established with the required confidence; success is not claimed."
        if status == GoalStatus.PENDING and deadline is not None and now >= deadline:
            notes += " The measurement window has ended with the result undetermined; operator review is required."
        before = len(c["excluded"].get("joined_before_start", []))
        if before:
            notes += f" {before} members joined before the experiment started and are not counted."
        back = len(c["excluded"].get("present_at_start", []))
        if back:
            notes += f" {back} members present at the start left and rejoined; they are not counted."
        secondary = self._secondary(task, ev)
        if ev.get("not_measured"):
            notes += " Not measured: " + "; ".join(f"{k} ({v})" for k, v in sorted(ev["not_measured"].items())) + "."
        outcome = VerifiedOutcome(
            objective_id=task.objective_id, status=status, value=float(ev["confirmed"]), target=target,
            uncertainty=(ev["upper"] - ev["lower"]) / 2.0, evaluated_at=now,
            evidence_refs=[f"source:{self.source.name}", f"snapshot:hmac-sha256:{ev['snapshot']}"],
            excluded={k: len(v) for k, v in sorted(c["excluded"].items())}, notes=notes,
            secondary=secondary)
        use = getattr(self.source, "resource_usage", None)
        return self._emit(outcome, {"lower": ev["lower"], "upper": ev["upper"], "uncertain": unc,
                                    "members_listed": len(ev["members"]), "source_live": bool(self.source.live),
                                    "rules": self._loggable_rules({k: v for k, v in ev["rules"].items()
                                                                   if k != "counted_from_ts"}),
                                    "counted_from_ts": ev["rules"]["counted_from_ts"], "deadline": deadline,
                                    "not_measured": ev.get("not_measured", {}),
                                    "measurement_overhead": (use() or {}) if callable(use) else {}}, task)

    def _values(self, task: TaskSpec) -> Dict[str, float]:
        ev = self._evaluate(task)
        vals = {"membership.confirmed": float(ev["confirmed"]), "membership.uncertain": float(ev["uncertain"]),
                "membership.lower_bound": float(ev["lower"]), "membership.upper_bound": float(ev["upper"])}
        metric = task.success.get("metric")
        if isinstance(metric, str) and metric:
            vals[metric] = float(ev["confirmed"])
        vals.update({q.name: q.value for q in self._secondary(task, ev)})
        return vals

    #: verifiable intermediate outcomes of CAM's own actions (harness.discord.verifiable_queries): metric prefix ->
    #: the evidence source's reader (people responding to a message; people joining through an invite)
    VERIFIABLE_READERS = {"discord.human_responses.": "message_responses", "discord.invite_joins.": "invite_uses"}

    def _verifiable_value(self, metric: str) -> Optional[float]:
        for prefix, fn in self.VERIFIABLE_READERS.items():
            if metric.startswith(prefix):
                read = getattr(self.source, fn, None)
                if not callable(read):
                    return None
                key = metric[len(prefix):]
                if fn == "message_responses":
                    cid, _, mid = key.partition(".")
                    return float(read(cid, mid)) if cid and mid else None
                return float(read(key))
        return None

    def measure(self, queries: Sequence[OutcomeQuery]) -> List[OutcomeObservation]:
        if self.pinned_task is None:
            raise RuntimeError("measure() needs the operator's task: construct the verifier with pinned_task")
        now = self.clock.now()

        def values() -> Dict[str, float]:
            vals = self._values(self._current_task())
            for q in queries:
                if now >= q.due_at and q.metric.startswith(tuple(self.VERIFIABLE_READERS)):
                    try:
                        v = self._verifiable_value(q.metric)
                    except Exception:  # noqa: BLE001 — unobservable this time; never invented
                        v = None
                    if v is not None:
                        vals[q.metric] = v
            return vals
        return self._measure(queries, values, self.source.name)


# --------------------------------------------------------------------------------------------------------------
# metric threshold (a different family of objective, e.g. on the staging services)
# --------------------------------------------------------------------------------------------------------------
class MetricThresholdVerifier(SignedVerifier):
    """Objective: a directly measured metric reaches a target. ``success = {verifier: metric_threshold, metric,
    target}``; the metrics named in ``task.secondary_metrics`` are reported separately when the source has them."""

    def __init__(self, source: MetricSource, clock: Clock, state_dir: str, *, log_path: str = "",
                 pinned_task: Optional[TaskSpec] = None, operator_dir: str = ""):
        super().__init__(clock, state_dir, log_path=log_path, pinned_task=pinned_task, operator_dir=operator_dir)
        self.source = source

    def verify(self, task: TaskSpec) -> VerifiedOutcome:
        task = self._task(task)
        now = self.clock.now()
        qs = {q.name: q for q in self.source.read()}
        metric, target = str(task.success.get("metric", "")), float(task.success.get("target", 0))
        deadline = self._deadline(task, now)
        present = metric in qs
        value = float(qs[metric].value) if present else 0.0
        if present and target > 0 and value >= target:
            status = GoalStatus.ACHIEVED
        elif deadline is not None and now >= deadline and present:
            status = GoalStatus.FAILED
        else:
            status = GoalStatus.PENDING
        notes = (f"{metric} = {value:g} read from {self.source.name}." if present else
                 f"{metric} is not available from {self.source.name}; nothing is claimed.")
        if not present and deadline is not None and now >= deadline:
            notes += " The measurement window has ended with the result undetermined; operator review is required."
        secondary = [qs[n] for n in task.secondary_metrics if n in qs and n != metric]
        secondary.append(Quantity("secondary.time_elapsed_s", max(0.0, now - self._started(task, now)), "s"))
        outcome = VerifiedOutcome(objective_id=task.objective_id, status=status, value=value, target=target,
                                  evaluated_at=now, evidence_refs=[f"source:{self.source.name}"], notes=notes,
                                  secondary=secondary)
        return self._emit(outcome, {"metric_present": present, "source_live": bool(self.source.live),
                                    "deadline": deadline}, task)

    def measure(self, queries: Sequence[OutcomeQuery]) -> List[OutcomeObservation]:
        return self._measure(queries, lambda: {q.name: float(q.value) for q in self.source.read()}, self.source.name)


VERIFIERS = {"membership": MembershipVerifier, "metric_threshold": MetricThresholdVerifier}


def build_verifier(task: TaskSpec, state_dir: str, clock: Clock, source: Any, *, log_path: str = "",
                   pin: bool = True, cost_source: Optional[Callable[..., Dict[str, float]]] = None,
                   operator_dir: str = "") -> SignedVerifier:
    """Verifier for a task, chosen by ``task.success['verifier']``. ``cost_source(objective_id)``: CAM's resource
    use and spend for that objective (``authorization_cost_source``); ``operator_dir``: the run directory whose
    ``control.pub`` signs further assigned objectives (default: the directory above ``state_dir``)."""
    kind = str(task.success.get("verifier", ""))
    if kind not in VERIFIERS:
        raise ValueError(f"task.success.verifier must be one of {sorted(VERIFIERS)}, got {kind!r}")
    kw: Dict[str, Any] = {"log_path": log_path, "pinned_task": task if pin else None, "operator_dir": operator_dir}
    if kind == "membership":
        kw["cost_source"] = cost_source
    return VERIFIERS[kind](source, clock, state_dir, **kw)


def authorization_cost_source(policy: Any, currency_of: Callable[[str], str] = lambda _o: "") -> Callable[[str], Dict[str, Any]]:
    """CAM's resource use and spend for an objective, read from the independent authorization service's ledger
    (``PolicyEngine.limits_state``: what it charged for that task) — never from the learner's own counters."""
    def cost(objective_id: str) -> Dict[str, Any]:
        st = policy.limits_state() or {}
        t = (st.get("tasks") or {}).get(objective_id)
        if not isinstance(t, dict) or "used" not in t:
            raise LookupError(f"the authorization service holds no accounting for {objective_id!r}")
        used = t["used"]
        return {"money": float(used.get("money", 0.0)), "currency": currency_of(objective_id),
                "external_actions": float(used.get("external_actions", 0.0)),
                "decisions": float(used.get("decisions", 0.0)), "compute_s": float(used.get("compute_s", 0.0))}
    return cost
