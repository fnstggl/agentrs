"""The three evidence classes of the SkillWeaver port, kept STRUCTURALLY apart (P2 brief, Team SW).

``natural``           Executor episodes (no skill) on real development tasks: the learning-stream tasks and the
                      practice-pool tasks the builder chose. Their traces go through ``discovery.discover`` /
                      ``families``; L2 cases are built from them with the existing ``admission.l2_case_from_unit`` /
                      ``l2_case_from_proposer`` and judged by the unchanged ``admission.admit``. THE ONLY CLASS THAT
                      COUNTS TOWARD L2.
``reattempt_outcome`` A fresh copy of a learning-STREAM task run again with a candidate skill available, plus the
                      episode outcome bit the online protocol already provides for stream tasks. Diagnostic only: it
                      feeds repair / refine and never counts toward L2.
``practice_judged``   SkillWeaver synthetic practice: a builder-proposed task (or test arguments) and a builder-model
                      success verdict. Used for discovery (coverage: new candidate skills) and for repair / refine.
                      IT NEVER COUNTS TOWARD L2, and it never admits anything by itself: a skill discovered from
                      practice stays a held candidate until a NATURAL instance of its unit exists.

How the separation is enforced:

* each class has its own ``ClassedStore`` (a ``TraceStore`` that refuses traces of another class); the ``SkillsKit``
  that builds L2 cases only ever sees the natural store;
* ``check_l2_cases`` re-checks, before every ``admit``, that each L2 case comes from a natural trace (or, for an
  ``ArgProposer`` case, from a natural development instance) -- a practice or re-attempt case raises;
* SkillWeaver's own evidence (judge verdicts, practice tests, re-attempt outcomes) is written to ``SWEvidenceLog``, a
  hash-chained JSONL file, and NEVER into ``SkillRecord.evidence`` (whose L2 items are what ``record`` counts).
"""
from __future__ import annotations

import datetime as _dt
import fcntl
import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Iterable

from ..capture import Trace, TraceStore
from ..record import RegressionCase

NATURAL = "natural"
REATTEMPT = "reattempt_outcome"
PRACTICE = "practice_judged"
EVIDENCE_CLASSES = (NATURAL, REATTEMPT, PRACTICE)
COUNTS_TOWARD_L2 = {NATURAL: True, REATTEMPT: False, PRACTICE: False}

_lock = threading.Lock()


class EvidenceClassError(RuntimeError):
    """Evidence of one class was about to be used as another (e.g. practice as L2)."""


def tag(trace: Trace, cls: str, **meta: Any) -> Trace:
    if cls not in EVIDENCE_CLASSES:
        raise EvidenceClassError(f"unknown evidence class {cls!r}")
    trace.meta = {**(trace.meta or {}), "evidence_class": cls, **meta}
    return trace


def class_of(trace: Trace) -> str:
    return str((trace.meta or {}).get("evidence_class", ""))


class ClassedStore(TraceStore):
    """A ``TraceStore`` holding traces of exactly one evidence class."""

    def __init__(self, cls: str, traces: Iterable[Trace] = ()):
        if cls not in EVIDENCE_CLASSES:
            raise EvidenceClassError(f"unknown evidence class {cls!r}")
        self.cls = cls
        super().__init__(traces)

    def add(self, t: Trace) -> Trace:
        if class_of(t) != self.cls:
            raise EvidenceClassError(f"trace {t.trace_id} is {class_of(t) or 'untagged'!r}, this store holds "
                                     f"{self.cls!r}")
        return super().add(t)


def _case_trace_id(case: RegressionCase) -> str | None:
    src = str(case.source or "")
    if src.startswith("trace:"):
        return src[len("trace:"):].rsplit("#", 1)[0]
    return None


def check_l2_cases(cases: Iterable[RegressionCase], natural: ClassedStore, *,
                   natural_instances: Iterable[str] = ()) -> list[RegressionCase]:
    """Raise ``EvidenceClassError`` unless every L2 case is natural evidence: built from a trace in the natural store,
    or (an ``ArgProposer`` case, ``source`` not a trace) on a natural development instance (stream or pool)."""
    if natural.cls != NATURAL:
        raise EvidenceClassError("L2 cases must be checked against the natural store")
    inst = set(natural_instances)
    out = list(cases)
    for c in out:
        if c.level != "L2":
            continue
        tid = _case_trace_id(c)
        if tid is not None:
            t = natural.traces.get(tid)
            if t is None or class_of(t) != NATURAL:
                raise EvidenceClassError(f"L2 case {c.case_id} does not come from a natural trace")
        elif c.instance_ref not in inst:
            raise EvidenceClassError(f"L2 case {c.case_id} ({c.source}) is not on a natural development instance")
    return out


def _line_sha(line: str) -> str:
    return hashlib.sha256(line.encode()).hexdigest()


def _row_hash(row: dict[str, Any]) -> str:
    body = {k: v for k, v in row.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


class SWEvidenceLog:
    """Append-only, hash-chained JSONL of the port's own evidence (every row: ``evidence_class``, ``kind``, ``prev``
    = sha256 of the previous line, ``hash`` = sha256 of the row). Separate from the skill records on purpose."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    def record(self, evidence_class: str, kind: str, **row: Any) -> str:
        if evidence_class not in EVIDENCE_CLASSES:
            raise EvidenceClassError(f"unknown evidence class {evidence_class!r}")
        ts = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="microseconds")
        with _lock, self.path.open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.seek(0)
                lines = [x for x in f.read().splitlines() if x.strip()]
                rid = "swe-" + hashlib.sha256(f"{ts}|{len(lines)}|{kind}".encode()).hexdigest()[:16]
                rec = {"id": rid, "ts": ts, "evidence_class": evidence_class,
                       "counts_toward_L2": COUNTS_TOWARD_L2[evidence_class], "kind": kind,
                       **json.loads(json.dumps(row, default=str)), "prev": _line_sha(lines[-1]) if lines else ""}
                rec["hash"] = _row_hash(rec)
                f.seek(0, 2)
                f.write(json.dumps(rec, default=str) + "\n")
                f.flush()
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
        return rid

    def rows(self, evidence_class: str | None = None, kind: str | None = None) -> list[dict[str, Any]]:
        out = []
        for line in self.path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if (evidence_class is None or r.get("evidence_class") == evidence_class) and \
                    (kind is None or r.get("kind") == kind):
                out.append(r)
        return out

    def verify(self) -> list[str]:
        """Problems with the chain (empty = intact)."""
        errs, prev = [], ""
        for n, line in enumerate(x for x in self.path.read_text().splitlines() if x.strip()):
            r = json.loads(line)
            if r.get("prev", "") != prev:
                errs.append(f"row {n}: prev does not match the previous line")
            if r.get("hash") != _row_hash(r):
                errs.append(f"row {n}: hash does not match the row")
            prev = _line_sha(line)
        return errs


__all__ = ["NATURAL", "REATTEMPT", "PRACTICE", "EVIDENCE_CLASSES", "COUNTS_TOWARD_L2", "EvidenceClassError", "tag",
           "class_of", "ClassedStore", "check_l2_cases", "SWEvidenceLog"]
