"""Review 2, task 4: honest positives -- the recorded paid-smoke candidates through the CURRENT ladder from FRESH
libraries. No LLM call (the recorded outputs are replayed); nothing under P2_skills_impl or P2_skills_int is written.

 A  fresh-pipeline replay (the first review's replay_smoke.py construction): the 4 recorded outputs, in order, served
    by a replay model to SkillsKit.synthesize for the smoke's 4 units, then SkillsKit.admit. The replay model is not an
    LLMClient, so its calls are fake-origin: mechanics-mode library (allow_fake=True).
 B  production mode (allow_fake=False, real cost ledger read only): each record rebuilt from the LOGGED output of its
    recorded call (independent re-implementation of P2_skills_int/honest_positives.py), citing the recorded call id.
 C  as B with L-1 disabled (adversarial_new.NoL1Kit) -- does send_gmail_message reach admitted_L2 only because of L-1?

    cd /home/user/agentrs/swm && PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python \
        archaeology/raw/P2_review2_skills/honest_positives.py
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import LEDGER, OUT, SMOKE, dump, fresh_dir, world  # noqa: E402
from adversarial_new import NoL1Kit  # noqa: E402

from swm.llm import ChatResult, Usage, extract_json  # noqa: E402
from swm2.skills import AuditLog, LLMCallLog, SkillLibrary, Validator  # noqa: E402
from swm2.skills.admission import l1_case  # noqa: E402
from swm2.skills.generalize import ground_args  # noqa: E402
from swm2.skills.learner_tools import SkillsKit  # noqa: E402
from swm2.skills.record import Provenance, SkillRecord  # noqa: E402

ODIR = OUT / "honest_positives"


class ReplayLLM:
    alias = "replay-of-p2dev_skills_smoke"

    def __init__(self, calls):
        self.calls = list(calls)

    def chat(self, messages, *, purpose, max_tokens=4096, meta=None, **kw):
        c = self.calls.pop(0)
        return ChatResult(c["text"], c.get("reasoning", ""), Usage(calls=1),
                          {"choices": [{"finish_reason": c["finish_reason"]}]})


def row_of(rec, a) -> dict:
    defaults = {p["name"]: p.get("default") for p in (rec.signature or {}).get("params") or [] if p.get("has_default")}
    return {"name": rec.name, "status": rec.status, "route": rec.route_default,
            "post_kinds": sorted({e.post_kind for e in rec.effects if e.write}),
            "l1": a.get("l1"), "l2": a.get("l2"), "reasons": a.get("reasons"), "holds": a.get("holds"),
            "l2_args_at_default_or_empty": [
                {"case": c.case_id, "args": {k: [v, c.arg_provenance.get(k, "")] for k, v in c.args.items()
                                             if v in (None, "", [], {}) or (k in defaults and defaults[k] == v)}}
                for c in rec.regression_cases if c.level == "L2"],
            "l2_unbound": (rec.meta.get("l2_unbound") or [])[:6]}


def part_a() -> list[dict]:
    w = world()
    d = fresh_dir(ODIR / "A_replay")
    recorded = [json.loads(x) for x in (SMOKE / "llm_calls.jsonl").read_text().splitlines() if x.strip()]
    paid = json.loads((SMOKE / "summary.json").read_text())
    log = LLMCallLog(d / "llm_calls_replayed.jsonl")
    lib = SkillLibrary.open(d / "library", log, allow_fake=True, ledger=LEDGER)
    val = Validator(w["ad"], run_id="p2review2_replay", audit=AuditLog(d / "audit.jsonl"), audit_reference=True)
    kit = SkillsKit(lib, w["ad"], ReplayLLM(recorded), log, val, traces=w["store"], learner_run="p2dev_skills_smoke",
                    budget=12000, retry_budget=24000)
    rows = []
    for u in paid["units"]:
        s = kit.synthesize(u["unit"])
        r = {"unit": u["unit"], "synth_ok": s.get("ok"), "error": s.get("error")}
        if s.get("ok"):
            a = kit.admit(s["name"])
            r.update(row_of(lib.current(s["name"]), a))
        rows.append(r)
        print("A", json.dumps({k: r.get(k) for k in ("name", "status", "route", "synth_ok")}), flush=True)
    return rows


def part_bc(kit_cls, label: str) -> list[dict]:
    w = world()
    d = fresh_dir(ODIR / label)
    shutil.copy(SMOKE / "llm_calls.jsonl", d / "llm_calls.jsonl")
    log = LLMCallLog(d / "llm_calls.jsonl")
    lib = SkillLibrary.open(d / "library", log, ledger=LEDGER)                     # production mode
    val = Validator(w["ad"], run_id="p2review2_" + label, audit=AuditLog(d / "audit.jsonl"), audit_reference=True)
    kit = kit_cls(lib, w["ad"], None, log, val, traces=w["store"], learner_run="p2dev_skills_smoke")
    rows = []
    for c in log.all():
        if c.get("status") != "ok" or c.get("purpose") != "skill_synthesize":
            continue
        dct = extract_json(c["text"])
        unit = kit.unit(c["meta"]["unit"])
        tr = w["store"].get(unit.trace_id)
        others = [x for x in kit.same_key(unit.key) if x.trace_id != unit.trace_id]
        name = str(dct.get("name", "")).strip() or re.search(r"def\s+([A-Za-z_]\w*)\s*\(", dct["code"]).group(1)
        prov = Provenance(learner_run=c["learner_run"],
                          source_transitions=[f"trace:{tr.trace_id}#{i}" for i in
                                              sorted(set(unit.slice_steps) | {unit.write_step})]
                          + [f"trace:{u.unit_id}" for u in others][:5],
                          llm_call_ids=[c["call_id"]], kind="llm", origin="live")
        rec = SkillRecord(name=name, version=1, code=dct["code"].strip() + "\n", doc=str(dct.get("doc", ""))[:2000],
                          unit_key=unit.key, provenance=prov,
                          meta={"origin": "review-2 replay of a recorded smoke call", "unit": unit.unit_id,
                                "instance": unit.instance_ref})
        ra = dct.get("replay_args") or {}
        aprov, ungrounded = ground_args(ra, tr, skill_doc=rec.doc)
        rec.regression_cases.append(l1_case(rec, tr, w["ad"], ra, source=f"llm:{c['call_id']}",
                                            unit_steps=[unit.write_step], require_all=True, arg_provenance=aprov))
        if ungrounded:
            rec.meta["case_holds"] = [f"replay args not found in the source trace: {ungrounded}"]
            rec.holds = list(rec.meta["case_holds"])
        verdict = lib.call_verdict(c["call_id"])
        lib.propose(rec)
        kit.unit_of[name] = unit.unit_id
        a = kit.admit(name)
        r = {"call_id": c["call_id"], "ledger_verdict": verdict, **row_of(lib.current(name), a)}
        rows.append(r)
        print(label, json.dumps({k: r.get(k) for k in ("name", "status", "route", "ledger_verdict")}), flush=True)
    return rows


def main() -> None:
    ODIR.mkdir(parents=True, exist_ok=True)
    res = {"A_fresh_pipeline_replay_mechanics": part_a(),
           "B_production_recorded_calls": part_bc(SkillsKit, "B_production"),
           "C_production_L1_disabled": part_bc(NoL1Kit, "C_production_noL1")}
    dump(ODIR / "results.json", res)


if __name__ == "__main__":
    main()
