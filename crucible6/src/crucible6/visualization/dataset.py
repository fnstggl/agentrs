"""The Observatory's input, assembled read-only: telemetry runs, WS-DX discovery registries, historical evidence and
the replay index. Nothing here writes, locks or deletes anything it reads.

Discovery registries (WS-DX, Part III section 10 records) are JSON-lines stores, the candidate store separate from the
verified store. They are located by explicit paths or by file name under the registry roots:
``*candidate*.jsonl`` and ``*verified*.jsonl``. A verified record counts as a verified discovery only when its
verification_status is "verified" and its level is D1-D5 (D0 is never verified knowledge).
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from ..telemetry.loader import RunRecords, excluded_telemetry, load_tree
from .historical import C6_DIR, load_historical

CANDIDATE_GLOB = "*candidate*.jsonl"
VERIFIED_GLOB = "*verified*.jsonl"
VERIFIED_LEVELS = ("D1", "D2", "D3", "D4", "D5")
# A store under a directory whose name marks verifier calibration or smoke runs never counts toward discoveries
# (WS-DX writes production registries elsewhere; calibration verifies KNOWN cases by design).
CALIBRATION_DIR = re.compile(r"^(vcal|calib|calibration|smoke|fixture)", re.I)


def calibration_store(path, root=None) -> bool:
    """True when a directory between the registry root and the store file is named like a calibration or smoke
    run (only the part below `root` is examined; explicit paths without a root are never flagged)."""
    if root is None:
        return False
    try:
        parts = Path(path).relative_to(Path(root)).parts[:-1]
    except ValueError:
        return False
    return any(CALIBRATION_DIR.match(p) or "smoke" in p.lower() for p in parts)


def record_type(rec: dict) -> str | None:
    ext = rec.get("extension")
    return ext.get("record_type") if isinstance(ext, dict) else None


def excluded(rec: dict) -> str | None:
    """Why a registry record never counts as a discovery or candidate, or None."""
    ext = rec.get("extension") if isinstance(rec.get("extension"), dict) else {}
    if rec.get("_calibration_store"):
        return "calibration / smoke registry"
    if ext.get("calibration_reference"):
        return "calibration reference (privileged or scripted controller)"
    return None


@dataclass
class RegistryStore:
    kind: str                                    # candidate | verified
    paths: list = field(default_factory=list)
    records: list = field(default_factory=list)
    invalid: list = field(default_factory=list)  # [(path, line, error)]
    excluded_paths: list = field(default_factory=list)   # calibration / smoke stores (read, never counted)

    @property
    def production_paths(self) -> list:
        return [p for p in self.paths if p not in self.excluded_paths]

    @property
    def present(self) -> bool:
        """A production (non-calibration, non-smoke) store exists."""
        return bool(self.production_paths)


@dataclass
class ObservatoryData:
    runs: list                                    # RunRecords (live telemetry)
    historical: list                              # historical entries (historical.load_historical)
    candidates: RegistryStore
    verified: RegistryStore
    replays: list                                 # replay index entries (dicts)
    telemetry_roots: list
    generated_at: str
    source_commit: str | None
    excluded_telemetry: list = field(default_factory=list)   # run records under smoke / fixture directories
    universes: list = field(default_factory=list)            # Universe epoch series (evidence.load_universe)
    engineering: "ObservatoryData | None" = None              # ENGINEERING evidence: runs, stores, universes
    evidence_class: str = "main"                              # "main", "engineering" or "skills" (this dataset)
    skills: "ObservatoryData | None" = None                   # skill-instrument runs (visualization.skills)

    @property
    def verified_discoveries(self) -> list:
        """Verified-store records that count: status verified, level D1-D5, record type verified (or untyped), not
        from a calibration store and not a calibration reference."""
        return [r for r in self.verified.records
                if r.get("verification_status") == "verified" and r.get("discovery_level") in VERIFIED_LEVELS
                and record_type(r) in (None, "verified") and excluded(r) is None]

    @property
    def open_candidates(self) -> list:
        """Candidate-store records that are candidates (not verification outcomes) and count."""
        return [r for r in self.candidates.records if record_type(r) in (None, "candidate") and excluded(r) is None]

    @property
    def excluded_records(self) -> list:
        return [r for r in self.candidates.records + self.verified.records if excluded(r) is not None]

    def runs_for(self, experiment_id: str) -> list:
        return [r for r in self.runs if r.experiment_id == experiment_id]

    @property
    def experiments(self) -> list:
        seen = []
        for r in self.runs:
            if r.experiment_id and r.experiment_id not in seen:
                seen.append(r.experiment_id)
        return seen


def _find(roots, pattern: str, max_depth: int = 6, with_root: bool = False) -> list:
    out = []
    for root in roots or []:
        root = Path(root)
        if root.is_file():
            if fnmatch.fnmatch(root.name, pattern):
                out.append((root, None) if with_root else root)
            continue
        if not root.is_dir():
            continue
        base = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            if len(Path(dirpath).parts) - base >= max_depth:
                dirnames[:] = []
            dirnames.sort()
            out += [((Path(dirpath) / f, root) if with_root else Path(dirpath) / f) for f in sorted(filenames)
                    if fnmatch.fnmatch(f, pattern)]
    return sorted(set(out), key=lambda x: str(x[0] if with_root else x))


def load_registry(kind: str, paths) -> RegistryStore:
    """paths: [path] or [(path, registry_root or None)]."""
    pairs = [(Path(x[0]), x[1]) if isinstance(x, tuple) else (Path(x), None) for x in paths]
    st = RegistryStore(kind, [str(p) for p, _ in pairs])
    for p, root in pairs:
        if calibration_store(p, root):
            st.excluded_paths.append(str(p))
        with open(p, "rb") as f:
            data = f.read()
        for i, raw in enumerate(data.split(b"\n"), start=1):
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw.decode("utf-8"))
                if not isinstance(rec, dict) or "discovery_id" not in rec:
                    raise ValueError("not a discovery record (no discovery_id)")
            except (ValueError, UnicodeDecodeError) as e:
                st.invalid.append((str(p), i, str(e)))
                continue
            rec = dict(rec)
            rec["_store"] = kind
            rec["_path"] = str(p)
            rec["_calibration_store"] = calibration_store(p, root)
            st.records.append(rec)
    return st


def git_head(cwd=C6_DIR) -> str | None:
    """HEAD of the generating checkout; '+dirty' when src/ or scripts/ have uncommitted changes."""
    try:
        r = subprocess.run(["git", "-C", str(cwd), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
        st = subprocess.run(["git", "-C", str(cwd), "status", "--porcelain", "--", "src", "scripts"],
                            capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return r.stdout.strip() + ("+dirty" if st.returncode == 0 and st.stdout.strip() else "")


def load_replay_index(replay_dirs) -> list:
    out = []
    for d in replay_dirs or []:
        p = Path(d) / "index.json"
        if p.is_file():
            try:
                out += json.loads(p.read_text()).get("replays", [])
            except ValueError:
                continue
    return out


def _split_store(st: RegistryStore, eng_paths: set) -> tuple[RegistryStore, RegistryStore]:
    a = RegistryStore(st.kind, [p for p in st.paths if p not in eng_paths],
                      [x for x in st.records if x["_path"] not in eng_paths],
                      [x for x in st.invalid if x[0] not in eng_paths],
                      [p for p in st.excluded_paths if p not in eng_paths])
    b = RegistryStore(st.kind, [p for p in st.paths if p in eng_paths],
                      [x for x in st.records if x["_path"] in eng_paths],
                      [x for x in st.invalid if x[0] in eng_paths],
                      [p for p in st.excluded_paths if p in eng_paths])
    return a, b


def collect(telemetry_roots=(), registry_roots=(), candidate_paths=(), verified_paths=(), include_historical=True,
            replay_dirs=(), generated_at: str = "", source_commit: str | None = None, c6_dir=C6_DIR,
            runs: list | None = None) -> ObservatoryData:
    """Roots may be 'kind=path' (evidence.parse_root). Engineering runs (evidence.classify), their registry stores
    and Universe epoch files go to `.engineering`, skill-instrument runs (skills.is_skill_instrument) to `.skills`;
    neither ever enters the main dataset."""
    from . import evidence as EV
    from . import skills as SK
    tpaths, rpaths = EV.root_paths(telemetry_roots), EV.root_paths(registry_roots)
    if runs is None:
        runs = load_tree(tpaths) if tpaths else []
    runs = [r for r in runs if isinstance(r, RunRecords)]
    EV.annotate(runs, telemetry_roots)

    def pairs(explicit, pattern):
        seen, out = set(), []
        for x in [(Path(p), None) for p in explicit] + _find(rpaths, pattern, with_root=True):
            if str(x[0]) not in seen:
                seen.add(str(x[0]))
                out.append(x)
        return sorted(out, key=lambda x: str(x[0]))
    cand = load_registry("candidate", pairs(candidate_paths, CANDIDATE_GLOB))
    ver = load_registry("verified", pairs(verified_paths, VERIFIED_GLOB))
    eng_paths = {p for st in (cand, ver) for p in st.paths
                 if EV.store_is_engineering(p, [x for x in st.records if x["_path"] == p], runs)}
    cand_m, cand_e = _split_store(cand, eng_paths)
    ver_m, ver_e = _split_store(ver, eng_paths)
    universes = EV.find_universes(telemetry_roots, runs) if tpaths else []
    commit = source_commit if source_commit is not None else git_head(c6_dir)
    roots = [str(r) for r in telemetry_roots]
    eng_runs = [r for r in runs if r.evidence_class == EV.ENGINEERING]
    eng_univ = [u for u in universes if u["evidence_class"] == EV.ENGINEERING]
    engineering = None
    if eng_runs or eng_univ or eng_paths:
        engineering = ObservatoryData(runs=eng_runs, historical=[], candidates=cand_e, verified=ver_e, replays=[],
                                      telemetry_roots=roots, generated_at=generated_at, source_commit=commit,
                                      universes=eng_univ, evidence_class="engineering")
    sk_runs = [r for r in runs if r.evidence_class != EV.ENGINEERING and SK.is_skill_instrument(r)]
    sk_ids = {id(r) for r in sk_runs}
    skills = None
    if sk_runs:
        empty = lambda k: RegistryStore(k)  # noqa: E731  (skill runs have no discovery registry of their own)
        skills = ObservatoryData(runs=sk_runs, historical=[], candidates=empty("candidate"),
                                 verified=empty("verified"), replays=[], telemetry_roots=roots,
                                 generated_at=generated_at, source_commit=commit, evidence_class="skills")
    return ObservatoryData(
        runs=[r for r in runs if r.evidence_class != EV.ENGINEERING and id(r) not in sk_ids],
        historical=load_historical(c6_dir) if include_historical else [],
        candidates=cand_m,
        verified=ver_m,
        replays=load_replay_index(replay_dirs),
        telemetry_roots=roots,
        excluded_telemetry=[str(p) for p in excluded_telemetry(tpaths)] if tpaths else [],
        generated_at=generated_at,
        source_commit=commit,
        universes=[u for u in universes if u["evidence_class"] != EV.ENGINEERING],
        engineering=engineering, skills=skills)
