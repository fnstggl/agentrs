"""Read-only loaders for crucible6.run_record files (v1 and v2; telemetry.schema). Nothing here writes, creates,
locks or deletes a file, so reading a live run directory cannot interfere with training.

* `read_run_record(path)` is the strict reader with v1's semantics: it raises RunRecordError on a truncated last line,
  a schema / sequence / hash-chain break, a run_id change or an empty file, and returns the raw records.
* `load_run(path)` is the Observatory's lenient reader: it never raises on content, reports torn_lines,
  invalid_lines and chain_errors, and returns RunRecords with a NORMALISED VIEW of the records (`records`): the
  Observatory's own vocabulary, independent of the on-disk version:
    header (from run_start): experiment_id, phase, registry_entry, condition, architecture {name, family, version,
      commit, parameter_count, capabilities}, source {commit, worktree_dirty}, config {sha256}, learner_seed,
      world_distribution {family, split, n_worlds, ...}, track, budget, prior_experience, hardware;
    accounting (from progress) / checkpoint / evaluation / failure / run_end / discovery_ref / skill_stats, each with
      `counters` (schema.counters) where the record carries experience / compute, `seq`, `emitted_at` and `raw`.
  schedule and resume records stay in `lines` (raw) only.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import schema as S

TELEMETRY_GLOB = "run_record*.jsonl"
FAMILY_BY_NAME = (("cam_ablation", "cam_ablation"), ("cam", "cam"), ("ppo", "ppo_rnn"), ("random", "random"),
                  ("frozen", "frozen"), ("wait", "wait_only"), ("dreamer", "dreamer"), ("world_model", "world_model"),
                  ("wm", "world_model"), ("curiosity", "curiosity"), ("icm", "curiosity"), ("rnd", "curiosity"),
                  ("hier", "hierarchical"), ("scripted", "scripted_reference"))


@dataclass
class RunRecords:
    path: Path | None
    run_id: str | None = None
    header: dict | None = None
    records: list = field(default_factory=list)          # normalised view
    lines: list = field(default_factory=list)            # raw valid records, in file order
    end: dict | None = None
    torn_lines: list = field(default_factory=list)
    invalid_lines: list = field(default_factory=list)    # [(line number, error)]
    chain_errors: list = field(default_factory=list)
    last_line_sha256: str = S.GENESIS_PREV
    next_seq: int = 0
    raw_first: dict | None = None
    versions: list = field(default_factory=list)
    source: str = "run_record"                           # "run_record" | "historical"
    mtime: float | None = None

    @property
    def ok(self) -> bool:
        return self.header is not None and not self.chain_errors and not self.invalid_lines

    @property
    def status(self) -> str:
        if self.end is None:
            return "IN PROGRESS"
        return self.end["status"].upper().replace("_", " ")

    @property
    def experiment_id(self) -> str | None:
        return None if self.header is None else self.header.get("experiment_id")

    @property
    def phase(self) -> str | None:
        return None if self.header is None else self.header.get("phase")

    def by_type(self, record_type: str) -> list:
        return [r for r in self.records if r["record_type"] == record_type]

    def latest_counters(self) -> dict:
        for r in reversed(self.records):
            if isinstance(r.get("counters"), dict):
                return dict(r["counters"])
        return S.make_counters()


# ------------------------------------------------------------------------------------------------ strict (v1)
def read_run_record(path) -> list:
    """v1 semantics: verify schema, contiguous seq from 0, one run_id and the prev_sha256 chain; return records."""
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise S.RunRecordError("truncated last line")
    out, prev = [], S.GENESIS_PREV
    for i, line in enumerate(raw.split(b"\n")[:-1] if raw else []):
        try:
            rec = json.loads(line)
            S.validate_record(rec)
        except (ValueError, S.SchemaError) as e:
            raise S.RunRecordError(f"line {i}: {e}") from None
        if rec.get("seq") != i or rec.get("prev_sha256") != prev:
            raise S.RunRecordError(f"line {i}: schema / sequence / hash chain broken")
        if out and rec["run_id"] != out[0]["run_id"]:
            raise S.RunRecordError(f"line {i}: run_id changed")
        out.append(rec)
        prev = hashlib.sha256(line).hexdigest()
    if not out:
        raise S.RunRecordError("empty run record")
    return out


# ------------------------------------------------------------------------------------------------ normalisation
def family_of(name: str | None, declared: str | None = None) -> str:
    if declared in S.ARCH_FAMILIES:
        return declared
    n = (name or "").lower()
    for k, fam in FAMILY_BY_NAME:
        if k in n:
            return fam
    return "other"


def _header(r: dict, path=None) -> dict:
    rc = r.get("run_config") or {}
    env = r.get("environment") or {}
    arch = r.get("architecture") or {}
    name = arch.get("name") or arch.get("learner") or r.get("learner") or "unknown"
    wd = dict(r.get("world_distribution") or rc.get("world_distribution") or {})
    wd.setdefault("family", str(rc.get("world_id") or env.get("family") or env.get("world_id") or "unspecified"))
    wd.setdefault("split", "train")
    wd.setdefault("n_worlds", env.get("n_worlds"))
    targets = [t for t in (r.get("budget_targets") or []) if isinstance(t, (int, float))]
    budget = rc.get("max_transitions") or (max(targets) if targets else None)
    cfg = r.get("configuration")
    ex = rc.get("extra") if isinstance(rc.get("extra"), dict) else {}     # v1 harness: free fields live here
    phase = r.get("phase") if r.get("phase") in S.PHASES else (
        ex.get("phase") if ex.get("phase") in S.PHASES else S.phase_of(r))
    return {
        "record_type": "run_start", "seq": r["seq"], "emitted_at": r["time_utc"],
        "experiment_id": r.get("experiment_id") or rc.get("experiment_id") or ex.get("experiment_id") or (
            f"UNSPECIFIED:{Path(path).parent.parent.name}" if path else "UNSPECIFIED"),
        "phase": phase,
        "registry_entry": r.get("registry_entry") or rc.get("registry_entry") or ex.get("registry_entry"),
        "condition": r.get("condition") or ex.get("condition") or name,
        "architecture": {"name": name, "family": family_of(r.get("learner") or name, arch.get("family")),
                         "version": str(arch.get("version") or arch.get("contract_version") or "unversioned"),
                         "commit": r.get("source_commit"), "parameter_count": arch.get("parameter_count"),
                         "capabilities": sorted(arch.get("capabilities") or []), "trains": arch.get("trains")},
        "source": {"commit": r.get("source_commit"), "worktree_dirty": r.get("worktree_dirty")},
        "config": {"sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()},
        "learner_seed": r.get("learner_seed"), "world_distribution": wd, "track": r.get("track") or ex.get("track"),
        "budget": {"agent_environment_transitions": int(budget) if budget is not None else None},
        "prior_experience": r.get("experience_prior"), "hardware": r.get("hardware"),
        "not_measured": r.get("not_measured"),
        "discovery_protocol": bool(r.get("discovery_protocol") or rc.get("discovery_protocol")
                                   or ex.get("discovery_protocol")), "raw": r}


def flatten_metrics(m, prefix: str = "", depth: int = 6) -> dict:
    """Nested metric dicts as one flat dict with dotted keys (top-level keys unchanged), e.g. WS-EXP's
    {"headline": {"heldout": {"caused": x}}} -> {"headline.heldout.caused": x}. Lists and scalars are kept as they
    are; nothing is computed. The nested original stays in the record's `raw`."""
    if not isinstance(m, dict):
        return {}
    out = {}
    for k, v in m.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and depth > 0:
            out.update(flatten_metrics(v, key + ".", depth - 1))
        else:
            out[key] = v
    return out


def _status(r: dict) -> str:
    if r.get("status") in S.RUN_STATUSES:
        return r["status"]
    reason = str(r.get("termination_reason") or "")
    return "failed" if reason == "error" else ("killed" if reason == "killed" else "completed")


def normalise(r: dict, ck_by_n: dict, path=None) -> dict | None:
    rt = r["record_type"]
    base = {"seq": r["seq"], "emitted_at": r["time_utc"], "raw": r}
    if "experience" in r or "compute" in r:
        base["counters"] = S.counters(r)
    if rt == "run_start":
        return _header(r, path)
    if rt == "progress":
        m = S.decode_nonfinite(r.get("training_metrics") or {})
        return {**base, "record_type": "accounting", "metrics": flatten_metrics(m),
                "phase_id": r.get("phase_id") or ((r.get("experience") or {}).get("current_world") or {}).get(
                    "world_id")}
    if rt == "checkpoint":
        n = r.get("agent_environment_transitions")
        ck = r.get("checkpoint_id") or f"t{n}"
        ck_by_n[n] = ck
        return {**base, "record_type": "checkpoint", "checkpoint_id": ck, "sha256": r.get("checkpoint_sha256"),
                "path": r.get("path"), "bytes": r.get("bytes"), "parameter_count": r.get("parameter_count")}
    if rt == "evaluation":
        n = r.get("at_agent_environment_transitions")
        ed = r.get("evaluation_distribution") or {"family": str(r.get("eval_set_id") or "unspecified"),
                                                  "split": "unrecorded", "n_worlds": None}
        return {**base, "record_type": "evaluation", "checkpoint_id": r.get("checkpoint_id") or ck_by_n.get(n),
                "checkpoint_sha256": r.get("checkpoint_sha256"), "at_agent_environment_transitions": n,
                "evaluation_distribution": ed, "kind": r.get("kind") or "competence",
                "capability_id": r.get("capability_id"), "condition": r.get("condition"),
                "evaluation_transitions": r.get("evaluation_transitions"),
                "metrics": flatten_metrics(S.decode_nonfinite(r.get("metrics") or {})),
                "per_world": S.decode_nonfinite(r.get("per_world") or []),
                "baselines": S.decode_nonfinite(r.get("baselines") or {}), "evidence_paths": r.get("evidence_paths")}
    if rt == "failure":
        return {**base, "record_type": "failure", "kind": r.get("kind") or "other", "message": str(r.get("error")),
                "fatal": bool(r.get("fatal", True))}
    if rt == "run_end":
        return {**base, "record_type": "run_end", "status": _status(r),
                "termination_reason": str(r.get("termination_reason")), "ended_at": r["time_utc"],
                "evidence_paths": r.get("evidence_paths"), "unreached_targets": r.get("unreached_targets"),
                "censored_targets": r.get("censored_targets")}
    if rt == "discovery_ref":
        return {**base, "record_type": "discovery_ref",
                **{k: r.get(k) for k in ("discovery_id", "store", "level", "verification_status",
                                         "mechanism_fingerprint", "registry_path", "first_observed_transition",
                                         "verification_interval", "parent_discovery_ids")}}
    if rt == "skill_stats":
        return {**base, "record_type": "skill_stats",
                "at_agent_environment_transitions": r.get("at_agent_environment_transitions"),
                "n_validated_skills": r.get("n_validated_skills"),
                "metrics": S.decode_nonfinite(r.get("metrics") or {}), "skills": r.get("skills") or []}
    return None                                                     # schedule, resume


def parse_lines(data: bytes, path=None) -> RunRecords:
    run = RunRecords(path=Path(path) if path else None)
    if not data:
        return run
    parts = data.split(b"\n")
    if parts[-1]:
        run.torn_lines.append(len(parts))
    prev, expected, ck_by_n = S.GENESIS_PREV, 0, {}
    for i, raw in enumerate(parts[:-1], start=1):
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
            S.validate_record(rec)
        except (ValueError, S.SchemaError) as e:
            run.invalid_lines.append((i, f"{type(e).__name__}: {e}"))
            continue
        if rec["seq"] != expected or rec["prev_sha256"] != prev:
            run.chain_errors.append(f"line {i}: sequence / prev_sha256 chain broken")
        if run.run_id is None:
            run.run_id = rec["run_id"]
            run.raw_first = rec
        elif rec["run_id"] != run.run_id:
            run.chain_errors.append(f"line {i}: run_id changed")
        if run.end is not None:
            run.chain_errors.append(f"line {i}: record after run_end")
        rt = rec["record_type"]
        if rt == "run_start" and run.header is not None:
            run.chain_errors.append(f"line {i}: second run_start")
        if rt != "run_start" and run.header is None:
            run.chain_errors.append(f"line {i}: {rt} before run_start")
        expected = rec["seq"] + 1
        prev = hashlib.sha256(raw).hexdigest()
        run.lines.append(rec)
        if rec["schema_version"] not in run.versions:
            run.versions.append(rec["schema_version"])
        view = normalise(rec, ck_by_n, path)
        if view is None:
            continue
        if rt == "run_start":
            run.header = run.header or view
        if rt == "run_end":
            run.end = view
        run.records.append(view)
    run.last_line_sha256 = prev
    run.next_seq = expected
    return run


def load_run(path) -> RunRecords:
    p = Path(path)
    with open(p, "rb") as f:
        data = f.read()
    run = parse_lines(data, p)
    try:
        run.mtime = p.stat().st_mtime
    except OSError:
        run.mtime = None
    return run


SMOKE_DIR = re.compile(r"(smoke|^fixture)", re.I)


def find_telemetry(roots, pattern: str = TELEMETRY_GLOB, max_depth: int = 6, exclude=SMOKE_DIR) -> list:
    """Run-record files under the roots (sorted). Read-only, depth-limited walk; symlinks not followed. Directories
    BELOW a root whose name matches `exclude` (default: smoke tests and fixtures) are not entered, so smoke runs never
    reach a production report; pass exclude=None to list everything (excluded_telemetry)."""
    out = []
    for root in roots or []:
        root = Path(root)
        if root.is_file():
            out.append(root)
            continue
        if not root.is_dir():
            continue
        base = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            if len(Path(dirpath).parts) - base >= max_depth:
                dirnames[:] = []
            dirnames[:] = sorted(d for d in dirnames if exclude is None or not exclude.search(d))
            out += [Path(dirpath) / f for f in sorted(filenames) if fnmatch.fnmatch(f, pattern)]
    return sorted(set(out))


def excluded_telemetry(roots, pattern: str = TELEMETRY_GLOB, max_depth: int = 6) -> list:
    """Run-record files under the roots that find_telemetry skips (smoke / fixture directories)."""
    return sorted(set(find_telemetry(roots, pattern, max_depth, exclude=None))
                  - set(find_telemetry(roots, pattern, max_depth)))


def load_tree(roots, pattern: str = TELEMETRY_GLOB, max_depth: int = 6) -> list:
    return [load_run(p) for p in find_telemetry(roots, pattern, max_depth)]


def is_append_of(old: bytes, new: bytes) -> bool:
    """True iff `new` extends `old` without changing any of its bytes (append-only between two reads)."""
    return new[: len(old)] == old
