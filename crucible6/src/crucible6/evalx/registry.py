"""Experiment registry helper (docs/EXPERIMENT_REGISTRY.json; INTERFACE_CONTRACTS section 7, MASTER_SPEC Part 19).

Rules implemented (the registry's own ``rules`` string): an experiment is registered BEFORE it runs with id, track,
hypothesis, metric, preregistered thresholds, world seed sets (training / sealed evaluation, disjoint), learner
seeds, controls and budget; results are APPENDED (commit, config, dependency versions, hardware, raw metric paths
with checksums, evaluation outputs, wall/compute cost, failures, reproduction command). Registered criteria are
never edited: ``append_results`` writes only the entry's ``results`` list (and, on request, its ``status``), binds
every result to a fingerprint of the registered entry, and refuses a result that carries criteria fields. Changing
criteria means registering a NEW entry (``register_superseding``) that names the entry it supersedes.

    problems = validate_entry(entry)                 # [] when valid
    report = validate_registry(load(path))           # {"ok", "duplicates", "entries": {id: [problems]}}
    fp = criteria_fingerprint(entry)                 # sha256 of the entry minus its mutable fields
    append_results(path, exp_id, result, expected_criteria_sha=fp)
    register_superseding(path, new_entry, supersedes="OLD-ID")

Two entry kinds: ``learning`` (acceptance L*, all fields of the rule) and ``engineering`` (acceptance E*: no learner
seeds or sealed seeds, but a fixed procedure + version, world seeds and negative controls that show the checks can
fail). The kind is ``entry["kind"]`` when present, else inferred from the acceptance id.
"""
from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

MUTABLE_FIELDS = ("results", "status")
# Fields a result may never carry: they belong to the registered criteria.
CRITERIA_KEYS = ("hypothesis", "metric", "metrics", "thresholds", "threshold_preregistered", "criteria", "decision_rule", "seeds",
                 "controls", "budget", "statistics", "procedure", "procedure_version")
# "outputs" holds the evaluation outputs / metric values ("metrics" is the registered metric DEFINITION, a criteria
# field, so a result never uses that key).
RESULT_REQUIRED = ("commit", "config", "dependency_versions", "hardware", "raw", "outputs", "wall_s", "failures",
                   "reproduction")
TRACKS = ("A", "B", "C", "D")


class RegistryError(ValueError):
    pass


# ---------------------------------------------------------------------------- io
def load(path) -> dict:
    return json.loads(Path(path).read_text())


def dumps(reg: Mapping) -> str:
    """The registry's on-disk format (json indent=1, ASCII, trailing newline), matching the existing file."""
    return json.dumps(reg, indent=1) + "\n"


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------- lookups
def _get(entry: Mapping, *paths: str) -> Any:
    """First present value among dotted paths (None if none is present)."""
    for p in paths:
        cur: Any = entry
        ok = True
        for part in p.split("."):
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            else:
                ok = False
                break
        if ok:
            return cur
    return None


def _empty(v) -> bool:
    return v is None or (isinstance(v, (str, list, dict, tuple)) and len(v) == 0)


def entry_kind(entry: Mapping) -> str:
    k = entry.get("kind")
    if k in ("learning", "engineering"):
        return k
    acc = str(entry.get("acceptance", ""))
    if acc.startswith("E"):
        return "engineering"
    return "learning"


def _explicit_seeds(spec) -> set | None:
    """A seed set given explicitly (list, or {"seeds": [...]}) -> set of ints; a rule-only spec -> None."""
    if isinstance(spec, list):
        return {int(s) for s in spec}
    if isinstance(spec, Mapping) and isinstance(spec.get("seeds"), list):
        return {int(s) for s in spec["seeds"]}
    return None


# ---------------------------------------------------------------------------- validation
def validate_entry(entry: Mapping) -> list[str]:
    """Problems with a registry entry under the registry rules ([] = valid)."""
    probs: list[str] = []
    if not isinstance(entry, Mapping):
        return ["entry is not an object"]
    kind = entry_kind(entry)
    if _empty(entry.get("id")):
        probs.append("missing id")
    if _empty(entry.get("acceptance")):
        probs.append("missing acceptance (the acceptance requirement id this experiment addresses)")
    if _empty(entry.get("hypothesis")):
        probs.append("missing hypothesis")
    if _empty(_get(entry, "metric", "metrics")):
        probs.append("missing metric(s)")
    # decision_rule.PASS is the L1-A2 registry layout (lead integration fix, 2026-12-06)
    if _empty(_get(entry, "thresholds", "statistics.threshold_preregistered", "criteria", "decision_rule.PASS",
                   "statistics.decision")):
        probs.append("missing preregistered thresholds (thresholds | statistics.threshold_preregistered | criteria | "
                     "decision_rule.PASS | statistics.decision)")
    if _empty(entry.get("controls")):
        probs.append("missing controls" + (" (engineering: negative controls showing the checks can fail)"
                                           if kind == "engineering" else ""))
    if _empty(entry.get("budget")):
        probs.append("missing budget")
    seeds = entry.get("seeds")
    if not isinstance(seeds, Mapping) or not seeds:
        probs.append("missing seeds")
        seeds = {}
    if kind == "learning":
        if entry.get("track") not in TRACKS:
            probs.append(f"track must be one of {TRACKS}, got {entry.get('track')!r}")
        for f in ("train_world_seeds", "sealed_eval_world_seeds", "learner_seeds"):
            if _empty(seeds.get(f)):
                probs.append(f"missing seeds.{f}")
        tr, ev = _explicit_seeds(seeds.get("train_world_seeds")), _explicit_seeds(seeds.get("sealed_eval_world_seeds"))
        if tr is not None and ev is not None and tr & ev:
            probs.append(f"training and sealed evaluation world seeds overlap ({len(tr & ev)} seeds)")
        sealed = seeds.get("sealed_eval_world_seeds")
        if isinstance(sealed, Mapping) and not (sealed.get("sha256_commitment") or isinstance(sealed.get("seeds"), list)):
            probs.append("sealed_eval_world_seeds needs a sha256_commitment (or explicit seeds)")
    else:
        if _empty(entry.get("procedure")):
            probs.append("missing procedure (engineering acceptance runs a fixed procedure)")
        if _empty(entry.get("procedure_version")):
            probs.append("missing procedure_version")
        if _empty(seeds.get("world_seeds")):
            probs.append("missing seeds.world_seeds")
    if "results" in entry and not isinstance(entry["results"], list):
        probs.append("results must be a list")
    return probs


def validate_registry(reg: Mapping) -> dict:
    exps = reg.get("experiments", [])
    ids = [e.get("id") for e in exps]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    entries = {str(e.get("id")): validate_entry(e) for e in exps}
    sup = {e.get("supersedes") for e in exps if e.get("supersedes")}
    missing_sup = sorted(s for s in sup if s not in ids)
    ok = not dup and not missing_sup and all(not p for p in entries.values())
    return {"ok": ok, "duplicates": dup, "missing_superseded": missing_sup, "entries": entries}


def criteria_fingerprint(entry: Mapping) -> str:
    """sha256 of the canonical JSON of the entry without its mutable fields: equal before and after any result is
    appended; any edit of registered criteria changes it."""
    frozen = {k: v for k, v in entry.items() if k not in MUTABLE_FIELDS}
    return hashlib.sha256(json.dumps(frozen, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_result(result: Mapping) -> list[str]:
    probs = [f"result missing {f}" for f in RESULT_REQUIRED if f not in result]
    bad = sorted(k for k in result if k in CRITERIA_KEYS)
    if bad:
        probs.append(f"result carries criteria fields {bad}: criteria are never changed by appending results "
                     "(register a superseding entry instead)")
    raw = result.get("raw")
    if raw is not None:
        if not isinstance(raw, Mapping) or _empty(raw.get("dir")) or _empty(raw.get("sha256sums_sha256")):
            probs.append("result.raw needs dir and sha256sums_sha256 (durable, checksummed raw outputs)")
    if "failures" in result and not isinstance(result["failures"], list):
        probs.append("result.failures must be a list (empty when there were none)")
    return probs


# ---------------------------------------------------------------------------- writing
def _find(reg: Mapping, exp_id: str) -> int:
    hits = [i for i, e in enumerate(reg.get("experiments", [])) if e.get("id") == exp_id]
    if not hits:
        raise RegistryError(f"no registered experiment {exp_id!r} (register before running)")
    if len(hits) > 1:
        raise RegistryError(f"experiment id {exp_id!r} is registered {len(hits)} times")
    return hits[0]


def append_results(path, exp_id: str, result: Mapping, *, expected_criteria_sha: str | None = None,
                   status: str | None = None) -> dict:
    """Append ``result`` to the registered entry ``exp_id`` and write the registry atomically. Only the entry's
    ``results`` list (and ``status`` when given) change; every other entry and every registered field are verified
    unchanged before writing. Returns the appended result (with ``criteria_sha256`` and ``appended_at``)."""
    path = Path(path)
    before_text = path.read_text()
    reg = json.loads(before_text)
    i = _find(reg, exp_id)
    entry = reg["experiments"][i]
    probs = validate_entry(entry)
    if probs:
        raise RegistryError(f"registered entry {exp_id!r} is not valid: {probs}")
    probs = validate_result(result)
    if probs:
        raise RegistryError(f"result rejected: {probs}")
    fp = criteria_fingerprint(entry)
    if expected_criteria_sha is not None and expected_criteria_sha != fp:
        raise RegistryError(f"criteria of {exp_id!r} changed since the result was bound to them "
                            f"(expected {expected_criteria_sha[:12]}, registered {fp[:12]})")
    if "criteria_sha256" in result and result["criteria_sha256"] != fp:
        raise RegistryError("result.criteria_sha256 does not match the registered entry")
    rec = copy.deepcopy(dict(result))
    rec["criteria_sha256"] = fp
    rec.setdefault("appended_at", _now())
    new = copy.deepcopy(reg)
    e2 = new["experiments"][i]
    e2.setdefault("results", []).append(rec)
    if status is not None:
        e2["status"] = str(status)
    # verification: nothing but results/status of this entry changed
    if criteria_fingerprint(e2) != fp:
        raise RegistryError("internal: registered fields changed")
    if {k: v for k, v in new.items() if k != "experiments"} != {k: v for k, v in reg.items() if k != "experiments"}:
        raise RegistryError("internal: registry header changed")
    for j, (a, b) in enumerate(zip(reg["experiments"], new["experiments"])):
        if j != i and a != b:
            raise RegistryError("internal: another entry changed")
    old_results = entry.get("results", [])
    if e2["results"][:len(old_results)] != old_results:
        raise RegistryError("internal: earlier results changed")
    if path.read_text() != before_text:
        raise RegistryError("registry changed on disk while appending; retry")
    _atomic_write(path, dumps(new))
    return rec


def register_superseding(path, new_entry: Mapping, supersedes: str) -> dict:
    """Register a NEW entry that replaces the criteria of ``supersedes`` (which stays untouched, results and all).
    The new entry needs its own id; it must not carry results."""
    path = Path(path)
    reg = json.loads(path.read_text())
    _find(reg, supersedes)
    e = copy.deepcopy(dict(new_entry))
    if e.get("id") == supersedes:
        raise RegistryError("a superseding entry needs a new id (criteria changes require a new entry)")
    if any(x.get("id") == e.get("id") for x in reg.get("experiments", [])):
        raise RegistryError(f"experiment id {e.get('id')!r} already registered")
    if e.get("results"):
        raise RegistryError("a new entry cannot carry results")
    e["supersedes"] = supersedes
    e.setdefault("registered_at", _now())
    probs = validate_entry(e)
    if probs:
        raise RegistryError(f"new entry is not valid: {probs}")
    new = copy.deepcopy(reg)
    new.setdefault("experiments", []).append(e)
    _atomic_write(path, dumps(new))
    return e


__all__ = ["load", "dumps", "validate_entry", "validate_registry", "validate_result", "criteria_fingerprint",
           "append_results", "register_superseding", "entry_kind", "RegistryError", "MUTABLE_FIELDS",
           "CRITERIA_KEYS", "RESULT_REQUIRED"]
