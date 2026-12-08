"""Load every artefact the observatory displays into a ``model.Collection``."""
from __future__ import annotations

from pathlib import Path

from ..model import Collection
from ..prov import SourceRegistry
from . import evalx, legacy_other, legacy_r, repro


def load_collection(root: Path) -> Collection:
    root = Path(root)
    reg = SourceRegistry(root)
    coll = Collection(root=str(root), reg=reg)
    evalx.load(coll, reg)
    legacy_r.load(coll, reg)
    legacy_other.load_run_checks(coll, reg)
    legacy_other.load_integrity(coll, reg)
    legacy_other.load_facts_probes(coll, reg)
    legacy_other.load_growth_and_mechanisms(coll, reg)
    legacy_other.load_revision_and_projection(coll, reg)
    legacy_other.load_state_files(coll, reg)
    repro.load(coll, reg)
    _dedupe(coll)
    return coll


def _dedupe(coll: Collection) -> None:
    for e in coll.experiments.values():
        seen, keep = set(), []
        for r in e.runs:
            k = (r.learner, r.seed)
            if k in seen:
                coll.warnings.append(f"{e.id}: duplicate run {k} in {r.src.path} ignored (first file kept)")
                continue
            seen.add(k)
            keep.append(r)
        e.runs = keep
