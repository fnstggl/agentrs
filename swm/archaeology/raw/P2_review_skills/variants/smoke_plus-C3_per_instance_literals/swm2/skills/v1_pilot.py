"""Import the LLM-written skills of a v1 run (e.g. the AutomationBench pilot ``results/ab_pilot_swm_s0``) as
*candidates*, with ``v1_artifact`` provenance that ``SkillLibrary`` verifies against the v1 store file and the v1 cost
ledger. Nothing is admitted here: imported records go through the same gate and ladder as swm2 synthesis.

The six pilot skills were written by the pilot's learner (DeepSeek Flash, ``learn_skills`` calls at 09:01:24,
09:05:36 and 09:18:40 UTC in results/cost_ledger.jsonl); they are the only v1 skills that exist. Their raw LLM
outputs and replay arguments were not kept by v1 (diagnosis §1.2, §1.5).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .record import Provenance, SkillRecord
from .signature import SignatureError, signature_from_source

TRACK_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LEDGER = TRACK_ROOT / "results" / "cost_ledger.jsonl"


def load_v1_store(run_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(run_dir) / "memory" / "final" / "swm.json").read_text())


def trajectory_for(run_dir: str | Path, task_id: str) -> Path | None:
    """The learning trajectory of a v1 run for ``task_id`` (learn_*), if any."""
    stem = task_id.replace(".", "_")
    hits = sorted((Path(run_dir) / "trajectories").glob(f"learn_*_{stem}.json"))
    return hits[0] if hits else None


def import_v1_skill(run_dir: str | Path, name: str, *, ledger: str | Path = DEFAULT_LEDGER) -> SkillRecord:
    """A candidate SkillRecord for v1 skill ``name`` of the run in ``run_dir``."""
    run_dir = Path(run_dir)
    store_path = run_dir / "memory" / "final" / "swm.json"
    sk = load_v1_store(run_dir)["skills"][name]
    run_id = run_dir.name
    try:
        sig = signature_from_source(sk["code"], name, param_docs=sk.get("params") or {}, require_annotations=False)
    except SignatureError:
        sig = None
    sources = []
    for task in sk.get("created_from") or []:
        tp = trajectory_for(run_dir, task)
        if tp is not None:
            sources.append(f"trace:{run_id}/{tp.stem}")
    prov = Provenance(learner_run=f"v1:{run_id}", source_transitions=sources,
                      llm_call_ids=[f"ledger:{Path(ledger)}#{run_id}@{sk.get('created', '')}"],
                      kind="v1_artifact", artifact=str(store_path))
    rec = SkillRecord(name=name, version=1, code=sk["code"].strip() + "\n", doc=sk.get("doc", ""),
                      signature=sig.to_dict() if sig else {}, tool_schema=sig.json_schema() if sig else {},
                      provenance=prov,
                      meta={"origin": "v1", "v1_status": sk.get("status"), "v1_params": sk.get("params") or {},
                            "v1_pre": sk.get("preconditions") or [], "v1_post": sk.get("postconditions") or [],
                            "source_model": sk.get("source_model", ""), "created_from": sk.get("created_from") or []})
    return rec


def import_all(run_dir: str | Path, **kw: Any) -> list[SkillRecord]:
    return [import_v1_skill(run_dir, n, **kw) for n in load_v1_store(run_dir)["skills"]]


__all__ = ["import_v1_skill", "import_all", "load_v1_store", "trajectory_for"]
