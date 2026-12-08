"""Discovery registries (directive Part III section 10; protocol section 7): two APPEND-ONLY JSONL stores.

    reg = Registry(root)                         # root/candidates.jsonl, root/verified.jsonl (evaluator-private)
    reg.append_candidate(rec); reg.append_verified(rec); reg.candidates(); reg.verified(); reg.check()

Every record has EXACTLY the section 10 keys, in the directive's order, plus one namespaced object ``extension``
(record type, schema version, timestamps, the full fingerprint object, the four timeline distinctions, the verifier's
per-check outcome, calibration and development flags, and the hash chain). Nothing is ever rewritten: a candidate's
verification outcome is a NEW candidate-store record (``extension.record_type = "verification_outcome"``) naming the
candidate it answers; a verified discovery is a record in the verified store. Each line carries
``extension.record_sha256`` (sha256 of the canonical JSON of the record without that field) and
``extension.prev_sha256`` (the previous line's record hash; "" for the first line), so an edit, deletion or
reordering of any earlier line is detected by `check`.

Timeline (section 10 "distinguish"):
* ``first_occurrence``: where the phenomenon first occurred (a trajectory record and tick; the exact lifetime
  transition only when the record carries an exact transition counter, i.e. a training-stream record);
* ``first_deliberate_reproduction``: the first checkpoint whose evaluation shows the phenomenon reproduced above the
  chance controls (reproducibility check on that checkpoint's evaluation worlds);
* ``first_competent_checkpoint``: the first checkpoint that passes the level's full test;
* ``first_independent_verification``: the verifier run on fresh worlds that confirmed it (time, set commitment).
Timing of competence is always the CHECKPOINT INTERVAL (after_transitions, by_transitions], never an exact step.

Refusals: the verified store accepts only ``verification_status == "verified"`` records with a complete verification
block, a non-calibration learner and a mechanism fingerprint; calibration references (privileged or scripted
controllers) can never enter it. Both stores refuse a root inside a declared learner-readable directory.
"""
from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import os
from pathlib import Path

REGISTRY_SCHEMA = "crucible6/discovery-registry/v1"
SECTION10_KEYS = ("discovery_id", "learner_id", "architecture_commit", "discovery_level", "mechanism_fingerprint",
                  "first_observed_transition", "first_verified_checkpoint", "verification_interval",
                  "total_training_transitions", "wall_clock_seconds", "compute_cost", "prediction_accuracy",
                  "intervention_score", "generalization_score", "functional_utility", "retention_score",
                  "parent_discovery_ids", "evidence_paths", "checkpoint_hash", "evaluation_seed_commitment",
                  "verification_status")
SECTION10_DEFAULTS = {"first_observed_transition": None, "first_verified_checkpoint": None,
                      "verification_interval": None, "total_training_transitions": None, "wall_clock_seconds": None,
                      "compute_cost": None, "prediction_accuracy": None, "intervention_score": None,
                      "generalization_score": None, "functional_utility": None, "retention_score": None,
                      "parent_discovery_ids": [], "evidence_paths": [], "verification_status": "pending"}
LEVELS = ("D0", "D1", "D2", "D3", "D4", "D5")
STATUSES = ("pending", "verified", "rejected", "duplicate", "not_testable", "calibration_only", "inconclusive")
RECORD_TYPES = ("candidate", "verification_outcome", "verified")
TIMELINE_KEYS = ("first_occurrence", "first_deliberate_reproduction", "first_competent_checkpoint",
                 "first_independent_verification")


class RegistryError(RuntimeError):
    pass


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def interval(checkpoints: list, index: int) -> dict:
    """The checkpoint interval of `checkpoints[index]` (list of {"id", "transitions"} in training order):
    {"checkpoint", "after_transitions" (previous checkpoint, 0 for the first), "by_transitions"}."""
    cur = checkpoints[index]
    prev = checkpoints[index - 1]["transitions"] if index > 0 else 0
    return {"checkpoint": cur["id"], "after_transitions": int(prev), "by_transitions": int(cur["transitions"])}


def timeline(checkpoints: list, reproduced: list, competent: list, first_occurrence: dict | None = None,
             verification: dict | None = None) -> dict:
    """The four section 10 distinctions from a learner's checkpoint series (training order). ``reproduced[i]``: the
    phenomenon was reproduced above the chance controls in checkpoint i's evaluation (the reproducibility check);
    ``competent[i]``: checkpoint i passed the level's full test; ``first_occurrence``: the detector's first
    occurrence; ``verification``: {"run", "at", "evaluation_seed_commitment", "checkpoint"} of the independent
    verification. Competence timing is the checkpoint interval; None where it never happened."""
    if not (len(checkpoints) == len(reproduced) == len(competent)):
        raise RegistryError("checkpoints, reproduced and competent differ in length")
    ts = [int(c["transitions"]) for c in checkpoints]
    if any(b <= a for a, b in zip(ts, ts[1:])):
        raise RegistryError("checkpoints must be in training order")
    r = next((i for i, x in enumerate(reproduced) if x), None)
    c = next((i for i, x in enumerate(competent) if x), None)
    return {"first_occurrence": first_occurrence,
            "first_deliberate_reproduction": None if r is None else interval(checkpoints, r),
            "first_competent_checkpoint": None if c is None else interval(checkpoints, c),
            "first_independent_verification": verification}


def make_record(*, discovery_id: str, learner_id: str, architecture_commit: str, discovery_level: str,
                fingerprint: dict, checkpoint_hash: str, evaluation_seed_commitment: str, record_type: str,
                timeline: dict | None = None, verification: dict | None = None, calibration_reference: bool = False,
                development: bool = True, notes: str = "", answers: str | None = None, **section10) -> dict:
    """A registry record: the section 10 keys in order (unknown keyword arguments refused) + ``extension``."""
    if discovery_level not in LEVELS:
        raise RegistryError(f"discovery_level must be one of {LEVELS}")
    if record_type not in RECORD_TYPES:
        raise RegistryError(f"record_type must be one of {RECORD_TYPES}")
    bad = set(section10) - set(SECTION10_KEYS)
    if bad:
        raise RegistryError(f"not section 10 keys: {sorted(bad)} (extensions go into the extension block)")
    vals = dict(copy.deepcopy(SECTION10_DEFAULTS), **section10)
    vals.update(discovery_id=discovery_id, learner_id=learner_id, architecture_commit=architecture_commit,
                discovery_level=discovery_level, mechanism_fingerprint=fingerprint["law_key"],
                checkpoint_hash=checkpoint_hash, evaluation_seed_commitment=evaluation_seed_commitment)
    if vals["verification_status"] not in STATUSES:
        raise RegistryError(f"verification_status must be one of {STATUSES}")
    tl = {k: None for k in TIMELINE_KEYS}
    tl.update(timeline or {})
    if set(tl) - set(TIMELINE_KEYS):
        raise RegistryError(f"unknown timeline keys {sorted(set(tl) - set(TIMELINE_KEYS))}")
    rec = {k: vals[k] for k in SECTION10_KEYS}
    rec["extension"] = {"schema": REGISTRY_SCHEMA, "record_type": record_type, "created_at": now_iso(),
                        "fingerprint": fingerprint, "timeline": tl, "verification": verification,
                        "calibration_reference": bool(calibration_reference), "development": bool(development),
                        "answers": answers, "notes": notes}
    return rec


def _canon(rec: dict) -> bytes:
    return json.dumps(rec, sort_keys=True, separators=(",", ":"), default=_json_default).encode()


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def record_sha256(rec: dict) -> str:
    r = copy.deepcopy(rec)
    r["extension"].pop("record_sha256", None)
    return hashlib.sha256(_canon(r)).hexdigest()


def _inside(path: Path, roots) -> bool:
    p = path.resolve()
    for r in roots:
        r = Path(r).resolve()
        if p == r or r in p.parents:
            return True
    return False


class Registry:
    CANDIDATES = "candidates.jsonl"
    VERIFIED = "verified.jsonl"

    def __init__(self, root, learner_readable_roots=()):
        self.root = Path(root)
        if _inside(self.root, learner_readable_roots):
            raise RegistryError(f"{self.root} is inside a learner-readable root; registries are evaluator-private")
        self.root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)

    # ------------------------------------------------------------------------------------------ append
    def _append(self, name: str, rec: dict) -> dict:
        path = self.root / name
        rows = self._read(path)
        rec = copy.deepcopy(rec)
        if set(k for k in rec if k != "extension") != set(SECTION10_KEYS) or list(rec)[:len(SECTION10_KEYS)] != list(
                SECTION10_KEYS):
            raise RegistryError("record does not have exactly the section 10 keys in order")
        rec["extension"]["prev_sha256"] = rows[-1]["extension"]["record_sha256"] if rows else ""
        rec["extension"]["record_sha256"] = record_sha256(rec)
        line = _canon(rec) + b"\n"
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)
        return rec

    def append_candidate(self, rec: dict) -> dict:
        if rec["extension"]["record_type"] not in ("candidate", "verification_outcome"):
            raise RegistryError("the candidate store takes candidate and verification_outcome records")
        if rec["extension"]["record_type"] == "candidate" and rec["verification_status"] != "pending":
            raise RegistryError("a new candidate is 'pending'")
        return self._append(self.CANDIDATES, rec)

    def append_verified(self, rec: dict) -> dict:
        ext = rec["extension"]
        if ext["record_type"] != "verified" or rec["verification_status"] != "verified":
            raise RegistryError("the verified store takes only verified records")
        if ext.get("calibration_reference"):
            raise RegistryError("calibration references are never discoveries")
        v = ext.get("verification") or {}
        if not v.get("verdict") == "VERIFIED" or not v.get("checks"):
            raise RegistryError("a verified record needs the verifier's VERIFIED verdict and its checks")
        if rec["discovery_level"] == "D0":
            raise RegistryError("D0 events are never counted as knowledge")
        if rec["discovery_level"] == "D4" and len(rec["parent_discovery_ids"]) < 2:
            raise RegistryError("a D4 record names at least two verified parents")
        known = {r["discovery_id"] for r in self.verified()}
        if rec["discovery_id"] in known:
            raise RegistryError(f"{rec['discovery_id']} is already registered")
        missing = [p for p in rec["parent_discovery_ids"] if p not in known]
        if missing:
            raise RegistryError(f"parents not in the verified registry: {missing}")
        return self._append(self.VERIFIED, rec)

    # ------------------------------------------------------------------------------------------ read / check
    @staticmethod
    def _read(path: Path) -> list:
        if not path.exists():
            return []
        return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]

    def candidates(self) -> list:
        return self._read(self.root / self.CANDIDATES)

    def verified(self) -> list:
        return self._read(self.root / self.VERIFIED)

    def check(self) -> dict:
        """Verify both hash chains; raises RegistryError on any edited, deleted or reordered line."""
        out = {}
        for name in (self.CANDIDATES, self.VERIFIED):
            rows = self._read(self.root / name)
            prev = ""
            for i, r in enumerate(rows):
                ext = r["extension"]
                if ext.get("prev_sha256") != prev:
                    raise RegistryError(f"{name} line {i + 1}: chain broken (a line was edited, removed or moved)")
                if record_sha256(r) != ext.get("record_sha256"):
                    raise RegistryError(f"{name} line {i + 1}: record hash mismatch (edited)")
                prev = ext["record_sha256"]
            out[name] = len(rows)
        return out

    def outcome_of(self, candidate_id: str) -> dict | None:
        rows = [r for r in self.candidates() if r["extension"].get("answers") == candidate_id]
        return rows[-1] if rows else None

    def verified_law_keys(self, learner_id: str | None = None) -> dict:
        """law_key -> discovery_id over the verified store (optionally one learner's records)."""
        return {r["mechanism_fingerprint"]: r["discovery_id"] for r in self.verified()
                if learner_id is None or r["learner_id"] == learner_id}


def discovery_id(prefix: str, learner_id: str, law_key: str, level: str, extra: str = "") -> str:
    h = hashlib.sha256(f"{learner_id}|{law_key}|{level}|{extra}".encode()).hexdigest()[:16]
    return f"{prefix}-{level}-{h}"
