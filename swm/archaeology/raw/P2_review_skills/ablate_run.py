"""Re-run the admission ladder on the two smoke records with ONE code variant (no LLM call).

    python ablate_run.py <variant dir> <out dir>

Same procedure as P2_skills_impl/resynth.py ``revalidate`` (records reset to the candidate synthesis stored, L1 case
kept, replay-arg provenance and reference writes recomputed with the variant's code, then SkillsKit.admit), but:
the source library is a copy of the smoke library at commit e023dcd (state right after the paid smoke), and every
output goes to <out dir>. Verdicts come only from the variant's admission code.
"""
from __future__ import annotations

import dataclasses
import json
import re
import shutil
import sys
from pathlib import Path

variant = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
HERE = Path(__file__).resolve().parent
TRACK = HERE.parents[2]
sys.path[:0] = [str(variant), str(TRACK / "src")]

import swm2.skills  # noqa: E402
assert Path(swm2.skills.__file__).resolve().is_relative_to(variant), swm2.skills.__file__
from swm2.skills import AuditLog, LLMCallLog, SkillLibrary, Validator  # noqa: E402
from swm2.skills.ab import ABSkillEnv, is_dev  # noqa: E402
from swm2.skills.admission import reference_writes  # noqa: E402
from swm2.skills.capture import TraceStore, from_v1_trajectory  # noqa: E402
from swm2.skills.generalize import ground_args  # noqa: E402
from swm2.skills.learner_tools import SkillsKit  # noqa: E402

PILOT = TRACK / "results" / "ab_pilot_swm_s0"
SMOKE = TRACK / "archaeology" / "raw" / "P2_skills_impl" / "p2dev_skills_smoke"


def task_name_from_file(p: Path) -> str:
    m = re.match(r"(?:learn|test)_\d+_([a-z]+)_(.+)$", p.stem)
    return f"{m.group(1)}.{m.group(2)}" if m else ""


def main() -> None:
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    shutil.copytree(HERE / "bundles" / "lib_smoke", out / "src_library")
    shutil.copy(SMOKE / "llm_calls.jsonl", out / "llm_calls.jsonl")
    ad = ABSkillEnv()
    store = TraceStore()
    for p in sorted((PILOT / "trajectories").glob("*.json")):
        if is_dev(task_name_from_file(p)):
            store.add(from_v1_trajectory(p))
    log = LLMCallLog(out / "llm_calls.jsonl")
    src = SkillLibrary.open(out / "src_library", log)
    lib = SkillLibrary.open(out / "library", log)
    audit = AuditLog(out / "audit.jsonl")
    val = Validator(ad, run_id="p2review:" + variant.name, audit=audit, audit_reference=True)
    kit = SkillsKit(lib, ad, None, log, val, traces=store, learner_run="p2dev_skills_smoke")
    rows = []
    for old in sorted(src.records(), key=lambda r: r.record_id):
        rec = dataclasses.replace(
            old, status="candidate", status_before_suspect="", route_default="skip", evidence=[], holds=[],
            gate={}, repairs=0, uses_ok=0, uses_failed=0,
            regression_cases=[c for c in old.regression_cases if c.level == "L1"],
            meta={k: v for k, v in old.meta.items() if k in ("unit", "origin", "instance")})
        unit = kit.unit(rec.meta["unit"])
        tr = store.get(unit.trace_id)
        bad_all = []
        for c in rec.regression_cases:
            c.arg_provenance, bad = ground_args(c.args, tr, skill_doc=rec.doc)
            c.expected_requests = reference_writes(tr, ad, [unit.write_step])
            bad_all += bad
        rec.meta["case_holds"] = [f"replay args not found in the source trace: {bad_all}"] if bad_all else []
        rec.holds = list(rec.meta["case_holds"])       # as SkillsKit.synthesize stores it
        lib.propose(rec)
        kit.unit_of[rec.name] = unit.unit_id
        ladder = kit.admit(rec.name, rec.version)
        after = lib.get(rec.name, rec.version)
        rows.append({"record_id": rec.record_id, "status": after.status, "holds": after.holds,
                     "reasons": ladder.get("reasons"), "l1": ladder.get("l1"), "l2": ladder.get("l2"),
                     "literal_classes": {x.value: x.cls for x in after.literals
                                         if x.cls not in ("label", "instruction", "syntax", "catalogue")},
                     "l2_unbound": (after.meta.get("l2_unbound") or [])[:3]})
    res = {"variant": variant.name, "rows": rows,
           "final": {r["record_id"]: r["status"] for r in rows}, "audit_agreement": audit.agreement()}
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False))
    print(json.dumps(res["final"]))


if __name__ == "__main__":
    main()
