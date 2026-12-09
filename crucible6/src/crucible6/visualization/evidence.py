"""Evidence classes and record roots (Observatory, R1 round 2).

Every run is assigned an evidence class FROM ITS OWN RECORDS, never from a hard-coded run name:

1. a declared class: `evidence_class` in run_start, run_config or run_config.extra; or a `label` there containing
   "ENGINEERING"; or `engineering: true`;
2. an experiment id that marks a demo (a "demo" token, e.g. PERSIST-DEMO-20261208, c6-cl-demo-1) -> engineering;
3. discovery_protocol true -> discovery (the Phase 2 discovery comparisons);
4. otherwise development (a development run outside the discovery protocol, e.g. a throughput measurement).
(Smoke tests are kept out earlier, by the smoke / fixture directory exclusion of telemetry.loader.)

ENGINEERING runs, the registry stores and Universe epoch statistics that belong to them form a separate dataset
(ObservatoryData.engineering). They never enter the main figures, the Phase 2 discovery comparisons or the headline
counts. A registry store belongs to engineering when the learner it names is an engineering run, or else when the
nearest directory above the store that holds run records holds only engineering runs.

Record roots may carry a kind label, `kind=path` (e.g. persist=/workspace/crucible6-runs/persist). The kind is shown
with every run found under that root; it is a label, not the evidence class.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ENGINEERING, DISCOVERY, DEVELOPMENT = "engineering", "discovery", "development"
DEMO_RE = re.compile(r"(^|[^a-z])demo([^a-z]|$)", re.I)
ENG_RE = re.compile(r"engineering", re.I)
UNIVERSE_GLOB = "universe_epochs*.jsonl"


def parse_root(spec) -> tuple[str | None, Path]:
    """'kind=path' -> (kind, path); a plain path -> (None, path). A kind is [A-Za-z0-9_-]+."""
    s = str(spec)
    m = re.match(r"^([A-Za-z0-9_-]+)=(.+)$", s)
    if m and not Path(s).exists():
        return m.group(1), Path(m.group(2))
    return None, Path(s)


def root_paths(roots) -> list:
    return [parse_root(r)[1] for r in roots or []]


def root_kind(path, roots) -> str | None:
    p = Path(path).resolve()
    best = None
    for spec in roots or []:
        kind, root = parse_root(spec)
        try:
            r = root.resolve()
        except OSError:
            continue
        if (p == r or r in p.parents) and (best is None or len(r.parts) > best[0]):
            best = (len(r.parts), kind)
    return None if best is None else best[1]


def classify(run) -> tuple[str, str]:
    """(evidence class, the record field it comes from) of a RunRecords with a header."""
    raw = run.header.get("raw") or {}
    rc = raw.get("run_config") if isinstance(raw.get("run_config"), dict) else {}
    ex = rc.get("extra") if isinstance(rc.get("extra"), dict) else {}
    for src, d in (("run_start", raw), ("run_config", rc), ("run_config.extra", ex)):
        v = d.get("evidence_class")
        if isinstance(v, str) and v.strip():
            return v.strip().lower(), f"{src}.evidence_class = {v}"
        lab = d.get("label") or d.get("evidence_label")
        if isinstance(lab, str) and ENG_RE.search(lab):
            return ENGINEERING, f"{src}.label = {lab}"
        if d.get("engineering") is True:
            return ENGINEERING, f"{src}.engineering = true"
    exp = run.experiment_id or ""
    if DEMO_RE.search(exp):
        return ENGINEERING, f"experiment_id {exp} marks a demo"
    if run.header.get("discovery_protocol"):
        return DISCOVERY, "discovery_protocol = true"
    return DEVELOPMENT, "development run outside the discovery protocol"


def annotate(runs: list, roots) -> None:
    for r in runs:
        if r.header is None:
            r.evidence_class, r.evidence_reason = DEVELOPMENT, "no run_start"
        else:
            r.evidence_class, r.evidence_reason = classify(r)
        r.root_kind = root_kind(r.path, roots) if r.path is not None else None


def store_is_engineering(path, records: list, runs: list) -> bool:
    """True when the store's records name engineering learners, or (no learner matches) the nearest directory above
    the store that holds run records holds only engineering runs."""
    by_id = {r.run_id: r for r in runs}
    named = [by_id[x.get("learner_id")] for x in records if x.get("learner_id") in by_id]
    if named:
        return all(getattr(r, "evidence_class", None) == ENGINEERING for r in named)
    p = Path(path).resolve()
    for anc in p.parents:
        here = [r for r in runs if r.path is not None and anc in Path(r.path).resolve().parents]
        if here:
            return all(getattr(r, "evidence_class", None) == ENGINEERING for r in here)
    return False


EPOCH_FIELDS = {
    "live_artifacts": ("artifacts", "live"),
    "record_cells": ("inscriptions", "record_cells"),
    "marked_cells": ("inscriptions", "marked_cells"),
    "spontaneous_reactions": ("reactions", "spontaneous"),
    "agent_catalysed_reactions": ("reactions", "agent_catalysed"),
    "bond_units_made": ("reactions", "bond_units_made"),
    "excitation_firings": ("reactions", "excitation_firings"),
    "births": ("population", "births"),
    "deaths": ("population", "deaths"),
    "alive_mean": ("population", "alive_mean"),
    "agent_energy_total": ("resources", "agent_energy_total"),
    "heat_total": ("resources", "heat_total"),
    "energy_in_epoch": ("resources", "energy_in_epoch"),
    "energy_out_epoch": ("resources", "energy_out_epoch"),
}


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def load_universe(path) -> dict:
    """Compact per-epoch series of one universe_epochs*.jsonl (read-only; a torn last line is ignored)."""
    out = {"path": str(path), "end_tick": [], "epochs": 0, "invalid_lines": 0, "torn": False, "condition": None,
           "universe": None, "format": None, **{k: [] for k in EPOCH_FIELDS}, "matter_cells_total": []}
    data = Path(path).read_bytes()
    lines = data.split(b"\n")
    if lines and lines[-1]:
        out["torn"] = True
    for raw in lines[:-1]:
        if not raw.strip():
            continue
        try:
            e = json.loads(raw)
        except ValueError:
            out["invalid_lines"] += 1
            continue
        if not isinstance(e, dict) or not _num(e.get("end_tick")):
            out["invalid_lines"] += 1
            continue
        out["format"] = out["format"] or e.get("format")
        out["condition"] = out["condition"] or e.get("condition")
        out["universe"] = out["universe"] or e.get("universe")
        out["end_tick"].append(e["end_tick"])
        for k, (a, b) in EPOCH_FIELDS.items():
            v = (e.get(a) or {}).get(b) if isinstance(e.get(a), dict) else None
            out[k].append(v if _num(v) else None)
        mc = (e.get("resources") or {}).get("matter_cells") if isinstance(e.get("resources"), dict) else None
        out["matter_cells_total"].append(sum(mc) if isinstance(mc, list) and all(_num(x) for x in mc) else None)
        out["epochs"] += 1
    return out


def find_universes(roots, runs: list) -> list:
    """Universe epoch files under the roots, each linked to the run record in the same directory (if any), with that
    run's evidence class. Smoke / fixture directories are skipped as for run records."""
    from ..telemetry.loader import find_telemetry
    by_dir = {str(Path(r.path).parent): r for r in runs if r.path is not None}
    out = []
    for p in find_telemetry(root_paths(roots), pattern=UNIVERSE_GLOB):
        u = load_universe(p)
        r = by_dir.get(str(Path(p).parent))
        u["run_id"] = r.run_id if r is not None else None
        u["experiment_id"] = r.experiment_id if r is not None else None
        u["evidence_class"] = getattr(r, "evidence_class", None) if r is not None else ENGINEERING
        u["evidence_reason"] = getattr(r, "evidence_reason", None) if r is not None else \
            "no run record beside the epoch file (shown with engineering evidence, never as a result)"
        u["root_kind"] = root_kind(p, roots)
        out.append(u)
    return out
