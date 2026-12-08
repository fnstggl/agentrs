"""The Crucible run record: one versioned, append-only, hash-chained JSON-lines file per run (directive Part IV 26.1;
INTERFACE_CONTRACTS_v5 sections 6-7). This module is the single definition (lead decision, 2026-12-08): emitters
(WS-LI harness, WS-DX, WS-WM, experiment scripts) import it; the Observatory reads with telemetry.loader.

Version 1 is WS-LI's "crucible6.run_record" v1 (benchmarks/step_accounting + benchmarks/runner as of c6/li-1),
mirrored field for field. Version 2 is a strict superset: every v1 record is a valid v2 record; v2 adds OPTIONAL
fields and two record types (V2_FIELDS, discovery_ref, skill_stats). Readers accept both versions.

Envelope (every record, both versions):
    schema          "crucible6.run_record"
    schema_version  1 or 2
    run_id          the same on every line of the file
    seq             0, 1, 2, ... (contiguous)
    record_type     RECORD_TYPES (v1: V1_RECORD_TYPES)
    time_utc        "%Y-%m-%dT%H:%M:%SZ" wall-clock metadata
    prev_sha256     sha256 (hex) of the previous line's bytes (without its newline); 64 zeros on the first line
Each line is json.dumps(record, sort_keys=True, allow_nan=False) (default separators) + "\\n", written with one
O_APPEND write and fsync. Rewriting, deleting, reordering or truncating an earlier line breaks seq or the chain.

Experience and compute (v1, unchanged): `experience` = ExperienceLedger.snapshot() {run, current_world, lifetime,
prior_environmental, pretraining, worlds}, each a STEP_COUNTER_KEYS dict (current_world adds world_id); `compute` =
COMPUTE_KEYS (cpu_seconds of this process, cpu_seconds_children, gpu_seconds = 0.0 without a GPU device else
measured or null, wall_clock_seconds, peak_rss_bytes, flops with flops_method). `counters(record)` derives the flat
Part III section 11 counters (COUNTERS, names verbatim) from those blocks; a quantity a record does not carry is
null, i.e. NOT MEASURED, never 0. run_start carries `not_measured` (NOT_MEASURED_26_1 -> null) with
`not_measured_status` "NOT_MEASURED".

Version 2 additions (all optional; a v2 writer may omit any):
* run_start: phase (PHASES; default from run_config.development: development, else confirmatory), registry_entry
  (required when phase is confirmatory), condition (arm), track, world_distribution (also accepted inside
  run_config, as v1 has it) with the sealed rule below, discovery_protocol (true when the run is part of a D0-D5
  discovery experiment; the discovery figures G01/G02/G05/G08/G15 use only such runs, or runs a WS-DX registry or a
  discovery_ref record names);
* evaluation: kind (EVAL_KINDS; default competence), capability_id, condition (zero_shot, adapted:<n>), per_world
  [{world_id, n_episodes, metrics}] (the unit of the seed x world bootstrap), baselines {name: metrics},
  evaluation_distribution {family, split, n_worlds, seed_commitment}, evidence_paths, evaluator;
* checkpoint: checkpoint_id, parameter_count; failure: kind (FAILURE_KINDS), fatal; run_end: status (RUN_STATUSES),
  evidence_paths; progress: phase_id;
* discovery_ref: a pointer to a WS-DX registry record (discovery_id, store, level, verification_status,
  mechanism_fingerprint, registry_path, first_observed_transition, verification_interval, parent_discovery_ids);
* skill_stats: at_agent_environment_transitions, n_validated_skills, metrics, skills;
* non-finite floats (a NaN loss) are written as the strings "nan", "inf", "-inf" instead of failing the write.

Rules enforced by validate_record: known record types only; envelope types; the per-type required v1 fields; types of
the v2 optional fields; a distribution whose split is "sealed" carries only a seed_commitment, never seeds; a
verified discovery_ref is never D0; a confirmatory run_start names its registry entry. Unknown extra fields are
allowed (v1 writers attach free fields). Never record credential names, tokens or salts.
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
from pathlib import Path

SCHEMA = "crucible6.run_record"
SCHEMA_VERSION = 2                       # what telemetry.writer writes
READABLE_VERSIONS = (1, 2)
GENESIS_PREV = "0" * 64
ENVELOPE = ("schema", "schema_version", "run_id", "seq", "record_type", "time_utc", "prev_sha256")

V1_RECORD_TYPES = ("run_start", "progress", "checkpoint", "evaluation", "schedule", "run_end", "failure", "resume")
V2_RECORD_TYPES = ("discovery_ref", "skill_stats")
RECORD_TYPES = V1_RECORD_TYPES + V2_RECORD_TYPES

# v1 (benchmarks/step_accounting): Part IV 26.1 fields a harness run does not measure, present as null.
NOT_MEASURED_26_1 = ("verified_discoveries", "unverified_discoveries", "learned_skill_statistics",
                     "causal_prediction_scores", "intervention_scores", "generalization", "retention")
NOT_MEASURED_STATUS = "NOT_MEASURED"
# v1 StepCounters fields (experience.run / current_world / lifetime / prior_environmental)
STEP_COUNTER_KEYS = ("environment_ticks", "agent_environment_transitions", "inactive_slot_steps", "episodes_completed",
                     "terminated", "truncated", "evaluation_transitions", "evaluation_environment_ticks",
                     "imagined_model_transitions", "replayed_transitions", "gradient_updates", "learner_updates")
EXPERIENCE_KEYS = ("run", "current_world", "lifetime", "prior_environmental", "pretraining", "worlds")
COMPUTE_KEYS = ("cpu_seconds", "cpu_seconds_children", "gpu_seconds", "gpu_note", "wall_clock_seconds",
                "peak_rss_bytes", "peak_rss_scope", "cpu_affinity", "training_flops", "inference_flops",
                "planning_flops", "flops_method")
# learners.interface (v5 contract)
ARCHITECTURE_KEYS = ("learner", "contract_version", "declared_priors", "parameter_count", "external_memory",
                     "training_mechanisms", "compute_counters", "capabilities", "trains")

# Part III section 11, verbatim: the flat view derived by counters()
COUNTERS = ("environment_ticks", "agent_environment_transitions", "evaluation_transitions",
            "imagined_model_transitions", "replayed_transitions", "gradient_updates", "training_flops",
            "planning_flops", "inference_flops", "cpu_seconds", "gpu_seconds", "wall_clock_seconds")
EXTRA_COUNTERS = ("peak_memory_bytes", "prior_agent_environment_transitions", "phase_agent_environment_transitions",
                  "lifetime_agent_environment_transitions")
ALL_COUNTERS = COUNTERS + EXTRA_COUNTERS

PHASES = ("development", "confirmatory", "diagnostic", "feasibility_reference", "historical", "test")
TRACKS = ("A", "B", "C", "D")
SPLITS = ("train", "validation", "sealed", "development", "calibration", "mixed")
EVAL_KINDS = ("competence", "prediction", "intervention", "generalization", "retention", "transfer",
              "exploration", "skill", "calibration", "other")
DISCOVERY_LEVELS = ("D0", "D1", "D2", "D3", "D4", "D5")
DISCOVERY_STORES = ("candidate", "verified")
VERIFICATION_STATUSES = ("pending", "verified", "rejected", "duplicate", "not_testable", "calibration_only",
                         "inconclusive", "retracted")
RUN_STATUSES = ("completed", "failed", "killed", "aborted", "budget_exhausted")
FAILURE_KINDS = ("nan_or_inf", "out_of_memory", "crash", "killed", "timeout", "budget_exceeded", "invalid_action",
                 "isolation_violation", "data_corruption", "evaluation_error", "other")
ARCH_FAMILIES = ("cam", "cam_ablation", "ppo_rnn", "random", "frozen", "wait_only", "world_model", "dreamer",
                 "curiosity", "hierarchical", "scripted_reference", "other")
# Scripted or privileged controllers are feasibility references only, never evidence of discovery.
REFERENCE_FAMILIES = ("scripted_reference",)
NONFINITE = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}

# Required fields per record type (v1 as WS-LI writes them; the snapshot pair experience/compute where v1 has it).
V1_REQUIRED = {
    "run_start": ("architecture", "learner", "learner_seed", "run_config", "environment", "budget_targets",
                  "experience_prior", "not_measured", "not_measured_status", "source_commit", "worktree_dirty"),
    "progress": ("training_metrics", "experience", "compute"),
    "checkpoint": ("agent_environment_transitions", "checkpoint_sha256", "experience", "compute"),
    "evaluation": ("evaluation_transitions", "metrics", "at_agent_environment_transitions", "experience",
                   "compute"),
    "schedule": ("reason",),
    "run_end": ("termination_reason", "experience", "compute"),
    "failure": ("error",),
    "resume": ("note",),
    "discovery_ref": ("discovery_id", "store", "level", "verification_status"),
    "skill_stats": ("at_agent_environment_transitions", "n_validated_skills"),
}
# Every v1 field by record type (documentation and the field table of docs/OBSERVATORY.md section 1).
V1_FIELDS = {
    "run_start": ("path", "architecture", "learner", "learner_seed", "configuration", "run_config", "environment",
                  "budget_targets", "experience_prior", "pretraining", "not_measured", "not_measured_status",
                  "source_commit", "worktree_dirty", "versions", "hardware"),
    "progress": ("training_metrics", "experience", "compute"),
    "checkpoint": ("targets", "agent_environment_transitions", "lifetime_transitions", "learner_updates",
                   "checkpoint_sha256", "bytes", "path", "experience", "compute"),
    "evaluation": ("checkpoint_sha256", "eval_set_id", "evaluation_transitions", "evaluation_environment_ticks",
                   "n_steps", "n_episodes", "metrics", "frozen", "at_agent_environment_transitions", "targets",
                   "experience", "compute"),
    "schedule": ("measured_active_transitions_per_s", "effective_max", "censored_targets", "reason",
                 "chunks_measured"),
    "run_end": ("termination_reason", "experience", "compute", "steady_active_transitions_per_s",
                "first_chunk_wall_s", "chunks", "censored_targets", "budget_targets", "unreached_targets"),
    "failure": ("error", "experience", "compute"),
    "resume": ("note",),
}
# v2 optional fields: name -> (kind, choices)
V2_FIELDS = {
    "run_start": {"phase": ("enum", PHASES), "registry_entry": ("str_or_null", ()), "condition": ("str", ()),
                  "discovery_protocol": ("bool", ()),
                  "track": ("enum", TRACKS), "world_distribution": ("distribution", ()),
                  "experiment_id": ("str", ())},
    "progress": {"phase_id": ("str_or_null", ())},
    "checkpoint": {"checkpoint_id": ("str", ()), "parameter_count": ("int_or_null", ())},
    "evaluation": {"kind": ("enum", EVAL_KINDS), "capability_id": ("str_or_null", ()),
                   "condition": ("str_or_null", ()), "per_world": ("per_world", ()), "baselines": ("dict", ()),
                   "evaluation_distribution": ("distribution", ()), "evidence_paths": ("strlist", ()),
                   "evaluator": ("dict", ()), "checkpoint_id": ("str_or_null", ())},
    "failure": {"kind": ("enum", FAILURE_KINDS), "fatal": ("bool", ())},
    "run_end": {"status": ("enum", RUN_STATUSES), "evidence_paths": ("strlist", ())},
    "discovery_ref": {"store": ("enum", DISCOVERY_STORES), "level": ("enum", DISCOVERY_LEVELS),
                      "verification_status": ("enum", VERIFICATION_STATUSES), "discovery_id": ("str", ()),
                      "mechanism_fingerprint": ("str_or_null", ()), "registry_path": ("str_or_null", ()),
                      "first_observed_transition": ("int_or_null", ()), "parent_discovery_ids": ("strlist", ())},
    "skill_stats": {"at_agent_environment_transitions": ("int_or_null", ()),
                    "n_validated_skills": ("int_or_null", ()), "metrics": ("dict", ()), "skills": ("list", ())},
}
_SHA = re.compile(r"^[0-9a-f]{64}$")


class SchemaError(ValueError):
    """A record that does not conform to crucible6.run_record v1 / v2."""


class RunRecordError(SchemaError):
    """A run-record file that fails its sequence / hash-chain / envelope checks (same name as v1's)."""


# ------------------------------------------------------------------------------------------------ helpers
def utc_now() -> str:
    import time
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def not_measured_block() -> dict:
    return {k: None for k in NOT_MEASURED_26_1}


def json_default(o):
    """v1's serialiser hook: numpy scalars and arrays, paths, dataclasses."""
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
    except ImportError:                                              # pragma: no cover
        pass
    if isinstance(o, Path):
        return str(o)
    if dataclasses.is_dataclass(o):
        return dataclasses.asdict(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def encode_nonfinite(v):
    """v2: non-finite floats -> 'nan' / 'inf' / '-inf' (recursively); numpy scalars -> Python."""
    if hasattr(v, "item") and not isinstance(v, (list, tuple, dict, str, bytes)):
        try:
            v = v.item()
        except (TypeError, ValueError):
            pass
    if isinstance(v, float) and not math.isfinite(v):
        return "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")
    if isinstance(v, dict):
        return {k: encode_nonfinite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [encode_nonfinite(x) for x in v]
    return v


def decode_nonfinite(v):
    if isinstance(v, str) and v in NONFINITE:
        return NONFINITE[v]
    if isinstance(v, dict):
        return {k: decode_nonfinite(x) for k, x in v.items()}
    if isinstance(v, list):
        return [decode_nonfinite(x) for x in v]
    return v


def encode_line(rec: dict) -> bytes:
    """The exact bytes of one line (without the newline), as v1 writes them."""
    return json.dumps(rec, sort_keys=True, default=json_default, allow_nan=False).encode()


def make_counters(**known) -> dict:
    """A complete flat counters dict: every ALL_COUNTERS name, null (NOT MEASURED) where not given."""
    bad = set(known) - set(ALL_COUNTERS)
    if bad:
        raise SchemaError(f"unknown counters {sorted(bad)}")
    return {k: known.get(k) for k in ALL_COUNTERS}


def counters(rec: dict) -> dict:
    """The flat Part III section 11 counters of a record from its experience / compute blocks (null when absent).
    cpu_seconds = this process + waited-for children when both are recorded."""
    exp = rec.get("experience") or {}
    run = exp.get("run") or {}
    comp = rec.get("compute") or {}
    cpu = comp.get("cpu_seconds")
    if cpu is not None and comp.get("cpu_seconds_children") is not None:
        cpu = cpu + comp["cpu_seconds_children"]
    peak = comp.get("peak_rss_bytes", comp.get("peak_memory_bytes"))
    return make_counters(
        environment_ticks=run.get("environment_ticks"),
        agent_environment_transitions=run.get("agent_environment_transitions"),
        evaluation_transitions=run.get("evaluation_transitions"),
        imagined_model_transitions=run.get("imagined_model_transitions"),
        replayed_transitions=run.get("replayed_transitions"), gradient_updates=run.get("gradient_updates"),
        training_flops=comp.get("training_flops"), planning_flops=comp.get("planning_flops"),
        inference_flops=comp.get("inference_flops"), cpu_seconds=cpu, gpu_seconds=comp.get("gpu_seconds"),
        wall_clock_seconds=comp.get("wall_clock_seconds"), peak_memory_bytes=peak,
        prior_agent_environment_transitions=(exp.get("prior_environmental") or {}).get(
            "agent_environment_transitions"),
        phase_agent_environment_transitions=(exp.get("current_world") or {}).get("agent_environment_transitions"),
        lifetime_agent_environment_transitions=(exp.get("lifetime") or {}).get("agent_environment_transitions"))


def experience_block(run: dict | None = None, current_world: dict | None = None, prior: dict | None = None,
                     world_id: str = "unspecified", pretraining=None) -> dict:
    """An `experience` snapshot in v1's shape from partial StepCounters dicts (missing keys -> 0 for the run's own
    counters, which the emitter is asserting it counted; pass None values explicitly for what it did not count)."""
    def full(d):
        d = d or {}
        return {k: d.get(k, 0) for k in STEP_COUNTER_KEYS}
    r, p = full(run), full(prior)
    cw = dict(full(current_world if current_world is not None else run), world_id=world_id)
    life = {k: None if r[k] is None or p[k] is None else r[k] + p[k] for k in STEP_COUNTER_KEYS}
    return {"run": r, "current_world": cw, "lifetime": life, "prior_environmental": p, "pretraining": pretraining,
            "worlds": [world_id]}


# ------------------------------------------------------------------------------------------------ validation
def _is_num(v) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)) or (isinstance(v, str) and v in NONFINITE)


def _type_ok(kind: str, v, choices=()) -> bool:
    if kind.endswith("_or_null"):
        if v is None:
            return True
        kind = kind[: -len("_or_null")]
    if kind == "str":
        return isinstance(v, str)
    if kind == "int":
        return isinstance(v, int) and not isinstance(v, bool)
    if kind == "bool":
        return isinstance(v, bool)
    if kind == "dict":
        return isinstance(v, dict)
    if kind == "list":
        return isinstance(v, list)
    if kind == "strlist":
        return isinstance(v, list) and all(isinstance(x, str) for x in v)
    if kind == "enum":
        return v in choices
    if kind == "distribution":
        return isinstance(v, dict)
    if kind == "per_world":
        return isinstance(v, list) and all(isinstance(w, dict) and "world_id" in w and isinstance(w.get("metrics"),
                                                                                                    dict) for w in v)
    raise AssertionError(kind)                                       # pragma: no cover


def _walk_keys(d):
    if isinstance(d, dict):
        for k, v in d.items():
            yield str(k)
            yield from _walk_keys(v)
    elif isinstance(d, list):
        for v in d:
            yield from _walk_keys(v)


def check_sealed(dist, where: str) -> None:
    """A sealed distribution may carry a seed commitment, never seeds."""
    if not isinstance(dist, dict):
        return
    if dist.get("split") == "sealed" or dist.get("sealed") is True:
        leaked = [k for k in _walk_keys(dist) if "seed" in k.lower() and k not in ("seed_commitment",
                                                                                  "sha256_commitment")]
        if leaked:
            raise SchemaError(f"{where}: a sealed distribution may carry only a seed commitment, found {leaked}")


def phase_of(run_start: dict) -> str:
    """v2 phase, else v1's run_config.development (True / absent -> development; False -> confirmatory)."""
    p = run_start.get("phase")
    if p in PHASES:
        return p
    dev = (run_start.get("run_config") or {}).get("development", True)
    return "development" if dev is not False else "confirmatory"


def validate_record(rec: dict) -> dict:
    """Raise SchemaError unless `rec` is a valid crucible6.run_record v1 or v2 record; return rec."""
    if not isinstance(rec, dict):
        raise SchemaError("a record is a JSON object")
    if rec.get("schema") != SCHEMA:
        raise SchemaError(f"schema {rec.get('schema')!r} is not {SCHEMA!r}")
    ver = rec.get("schema_version")
    if ver not in READABLE_VERSIONS:
        raise SchemaError(f"schema_version {ver!r} not readable ({READABLE_VERSIONS})")
    rt = rec.get("record_type")
    allowed = V1_RECORD_TYPES if ver == 1 else RECORD_TYPES
    if rt not in allowed:
        raise SchemaError(f"record_type {rt!r} is not a v{ver} record type")
    if not isinstance(rec.get("run_id"), str) or not rec["run_id"]:
        raise SchemaError("run_id must be a non-empty string")
    if not isinstance(rec.get("seq"), int) or isinstance(rec.get("seq"), bool) or rec["seq"] < 0:
        raise SchemaError("seq must be an integer >= 0")
    if not isinstance(rec.get("time_utc"), str):
        raise SchemaError("time_utc must be a string")
    if not isinstance(rec.get("prev_sha256"), str) or not _SHA.match(rec["prev_sha256"]):
        raise SchemaError("prev_sha256 must be 64 hex characters")
    missing = [k for k in V1_REQUIRED.get(rt, ()) if k not in rec]
    if missing:
        raise SchemaError(f"{rt}: missing {missing}")
    for k, (kind, choices) in V2_FIELDS.get(rt, {}).items():
        if k in rec and not _type_ok(kind, rec[k], choices):
            raise SchemaError(f"{rt}.{k}: {rec[k]!r} is not a valid {kind}" + (f" {choices}" if choices else ""))
    if rt == "run_start":
        check_sealed(rec.get("world_distribution"), "run_start.world_distribution")
        check_sealed((rec.get("run_config") or {}).get("world_distribution"), "run_start.run_config."
                                                                              "world_distribution")
        if phase_of(rec) == "confirmatory" and not rec.get("registry_entry"):
            raise SchemaError("a confirmatory run names its EXPERIMENT_REGISTRY entry (registry_entry)")
        if not isinstance(rec["not_measured"], dict):
            raise SchemaError("run_start.not_measured must be a dict (26.1 fields -> null)")
    if rt == "evaluation":
        check_sealed(rec.get("evaluation_distribution"), "evaluation.evaluation_distribution")
        if not isinstance(rec["metrics"], dict):
            raise SchemaError("evaluation.metrics must be a dict")
    if rt == "discovery_ref" and rec["store"] == "verified" and rec["level"] == "D0":
        raise SchemaError("D0 (novel observation) is never verified knowledge (Part III section 7)")
    return rec
