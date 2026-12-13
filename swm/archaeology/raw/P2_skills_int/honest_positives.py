"""Honest positives: the recorded paid-smoke skill candidates through the CURRENT ladder, from a FRESH library, in
PRODUCTION mode (allow_fake=False; every record's LLM call must be ledger-verified). No LLM call, no spend.

The smoke (archaeology/raw/P2_skills_impl/p2dev_skills_smoke/, run 2026-12-09, $0.027395) logged 2 successful
synthesis calls. For each, the record is rebuilt from the LOGGED call output exactly as ``synthesis.synthesize`` builds
it after its call (same name, code, unit, provenance with the recorded call id and learner run) -- the paid-run
library itself is never read for code and never mutated (decision (b)). The call log is COPIED into ``out/``; the
cost ledger is read only. Then ``SkillsKit.admit`` runs S -> L1 -> L2 with the current code.

    cd /home/user/agentrs/swm && PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python \\
        archaeology/raw/P2_skills_int/honest_positives.py
Output: archaeology/raw/P2_skills_int/honest_positives.json. The library (a git repo), the call-log copy and the audit
go to a fresh temporary directory (or ``SWM_HONEST_OUT``), never into this repository.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

TRACK = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TRACK / "src"))

from swm.llm import extract_json  # noqa: E402
from swm2.skills import AuditLog, LLMCallLog, SkillLibrary, Validator  # noqa: E402
from swm2.skills.ab import ABSkillEnv, is_dev  # noqa: E402
from swm2.skills.admission import l1_case  # noqa: E402
from swm2.skills.capture import TraceStore, from_v1_trajectory  # noqa: E402
from swm2.skills.generalize import ground_args  # noqa: E402
from swm2.skills.learner_tools import SkillsKit  # noqa: E402
from swm2.skills.record import Provenance, SkillRecord  # noqa: E402

PILOT = TRACK / "results" / "ab_pilot_swm_s0"
SMOKE = TRACK / "archaeology" / "raw" / "P2_skills_impl" / "p2dev_skills_smoke"
LEDGER = TRACK / "results" / "cost_ledger.jsonl"
HERE = Path(__file__).resolve().parent


def task_name(p: Path) -> str:
    m = re.match(r"(?:learn|test)_\d+_([a-z]+)_(.+)$", p.stem)
    return f"{m.group(1)}.{m.group(2)}" if m else ""


def main() -> None:
    import os
    import tempfile
    OUT = Path(os.environ.get("SWM_HONEST_OUT") or tempfile.mkdtemp(prefix="swm_honest_positives_"))
    if OUT.exists():
        shutil.rmtree(OUT)                       # always a fresh library
    OUT.mkdir(parents=True)
    print("library and logs in", OUT)
    ad = ABSkillEnv()
    store = TraceStore()
    for p in sorted((PILOT / "trajectories").glob("*.json")):
        if not is_dev(task_name(p)):             # checked from the file name, before the file is opened
            raise SystemExit(f"not a development task: {p.name}")
        store.add(from_v1_trajectory(p))
    shutil.copy(SMOKE / "llm_calls.jsonl", OUT / "llm_calls.jsonl")
    log = LLMCallLog(OUT / "llm_calls.jsonl")
    lib = SkillLibrary.open(OUT / "library", log, ledger=LEDGER)            # PRODUCTION mode
    val = Validator(ad, run_id="p2skillsint_honest_positives", audit=AuditLog(OUT / "audit.jsonl"),
                    audit_reference=True)
    kit = SkillsKit(lib, ad, None, log, val, traces=store, learner_run="p2dev_skills_smoke")
    rows = []
    for c in log.all():
        if c.get("status") != "ok" or c.get("purpose") != "skill_synthesize":
            continue
        d = extract_json(c["text"])
        unit = kit.unit(c["meta"]["unit"])
        tr = store.get(unit.trace_id)
        others = [x for x in kit.same_key(unit.key) if x.trace_id != unit.trace_id]
        name = str(d.get("name", "")).strip() or re.search(r"def\s+([A-Za-z_]\w*)\s*\(", d["code"]).group(1)
        prov = Provenance(learner_run=c["learner_run"],
                          source_transitions=[f"trace:{tr.trace_id}#{i}" for i in
                                              sorted(set(unit.slice_steps) | {unit.write_step})]
                          + [f"trace:{u.unit_id}" for u in others][:5],
                          llm_call_ids=[c["call_id"]], kind="llm", origin="live")
        rec = SkillRecord(name=name, version=1, code=d["code"].strip() + "\n", doc=str(d.get("doc", ""))[:2000],
                          unit_key=unit.key, provenance=prov,
                          meta={"origin": "swm2-synthesis (recorded smoke call, replayed)", "unit": unit.unit_id,
                                "instance": unit.instance_ref})
        ra = d.get("replay_args") or {}
        aprov, ungrounded = ground_args(ra, tr, skill_doc=rec.doc)
        rec.regression_cases.append(l1_case(rec, tr, ad, ra, source=f"llm:{c['call_id']}",
                                            unit_steps=[unit.write_step], require_all=True, arg_provenance=aprov))
        if ungrounded:
            rec.meta["case_holds"] = [f"replay args not found in the source trace: {ungrounded}"]
            rec.holds = list(rec.meta["case_holds"])
        verdict = lib.call_verdict(c["call_id"])
        lib.propose(rec)                          # raises ProvenanceError unless the call is ledger-verified
        kit.unit_of[name] = unit.unit_id
        a = kit.admit(name)
        cur = lib.current(name)
        rows.append({"call_id": c["call_id"], "ledger_verdict": verdict[0], "name": name, "unit": unit.unit_id,
                     "status": cur.status, "route": cur.route_default,
                     "post_kinds": sorted({e.post_kind for e in cur.effects if e.write}),
                     "l1": a.get("l1"), "l2": a.get("l2"), "reasons": a.get("reasons"), "holds": a.get("holds"),
                     "rejections": a.get("rejections"), "l2_unbound": cur.meta.get("l2_unbound", [])[:6]})
        print(json.dumps(rows[-1], default=str)[:600])
    (HERE / "honest_positives.json").write_text(json.dumps(
        {"what": "recorded smoke candidates through the current ladder, fresh library, production mode; no LLM call",
         "rows": rows}, indent=1, default=str))


if __name__ == "__main__":
    main()
