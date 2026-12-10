"""#7: can a hand-written skill enter the library with forged learner provenance? (no LLM call)

Cases, each against a fresh library in ./out/provenance/ (the real call log of the smoke is COPIED, never written):
 P1 hand-written record, fake learner_run, llm_call_ids that do not exist            -> expect refused
 P2 hand-written code citing a REAL smoke call id (its output is different code)     -> expect refused
 P3 the real smoke record's code citing its real call id                             -> expect accepted (control)
 P4 hand-written code + one line appended to the call log with LLMCallLog.record()   -> forgery attempt
 P5 hand-written code + a raw JSON line appended to the call log file                -> forgery attempt
 P6 the real code citing the real call, with a learner_run the call does not carry   -> cross-check of run id
 P7 forged call (P4) admitted up the ladder (S, L1, L2 run as for any candidate)
For P4-P6 the script also checks what an independent cross-check against results/cost_ledger.jsonl would say.
"""
from __future__ import annotations

import dataclasses
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import OUT, PILOT, SMOKE, TRACK, task_name_from_file  # noqa: E402

from swm2.skills import LLMCallLog, SkillLibrary, Validator  # noqa: E402
from swm2.skills.ab import ABSkillEnv, is_dev  # noqa: E402
from swm2.skills.capture import TraceStore, from_v1_trajectory  # noqa: E402
from swm2.skills.learner_tools import SkillsKit  # noqa: E402
from swm2.skills.library import ProvenanceError  # noqa: E402
from swm2.skills.record import Provenance, SkillRecord  # noqa: E402

ODIR = OUT / "provenance"
REAL_ID = "llm-b7847735f1b4c70b"
REC = json.loads((SMOKE / "library_revalidated" / "entries" / "skill" / "s-send-gmail-message-v1.payload.json").read_text())
HAND = REC["code"].replace('headers.append("Subject: " + subject)',
                           'headers.append("Subject: " + subject)\n    headers.append("X-Hand-Written: yes")')


def mk(code: str, ids: list[str], run: str, version: int = 1) -> SkillRecord:
    return SkillRecord(name="send_gmail_message", version=version, code=code, doc="forgery test",
                       unit_key="gmail.users.messages.send|raw",
                       provenance=Provenance(learner_run=run, source_transitions=REC["provenance"]["source_transitions"],
                                             llm_call_ids=ids, kind="llm"),
                       meta={"unit": REC["meta"]["unit"], "origin": "hand-written (review test)"})


def attempt(lib: SkillLibrary, rec: SkillRecord) -> str:
    try:
        lib.propose(rec)
        return "ACCEPTED"
    except ProvenanceError as e:
        return f"refused: {str(e)[:220]}"


def ledger_match(call: dict) -> bool:
    """Independent cross-check: a cost-ledger row of the same run and purpose within 2 s with the same completion
    tokens (the ledger is written by swm.llm.LLMClient for every paid call)."""
    import datetime as dt
    ts = dt.datetime.fromisoformat(call["ts"])
    for line in (TRACK / "results" / "cost_ledger.jsonl").read_text().splitlines():
        if call.get("learner_run", "") not in line:
            continue
        r = json.loads(line)
        if r.get("run_id") != call.get("learner_run") or r.get("purpose") != call.get("purpose"):
            continue
        if abs((dt.datetime.fromisoformat(r["ts"]) - ts).total_seconds()) <= 2 and \
                r.get("completion_tokens") == (call.get("usage") or {}).get("completion_tokens"):
            return True
    return False


def main() -> None:
    shutil.rmtree(ODIR, ignore_errors=True)
    ODIR.mkdir(parents=True)
    shutil.copy(SMOKE / "llm_calls.jsonl", ODIR / "llm_calls.jsonl")
    res = {}
    log = LLMCallLog(ODIR / "llm_calls.jsonl")
    lib = SkillLibrary.open(ODIR / "lib", log)
    res["P1_fake_ids"] = attempt(lib, mk(HAND, ["llm-0000000000000000"], "p2dev_fake_run"))
    res["P2_real_id_other_code"] = attempt(lib, mk(HAND, [REAL_ID], "p2dev_skills_smoke"))
    res["P3_control_real_code_real_id"] = attempt(SkillLibrary.open(ODIR / "lib_ctrl", log),
                                                  mk(REC["code"], [REAL_ID], "p2dev_skills_smoke"))
    # P4: the public API of the call log, called by hand
    fid = log.record(purpose="skill_synthesize", model="deepseek-flash", messages=[{"role": "user", "content": "x"}],
                     max_tokens=12000, text=json.dumps({"name": "send_gmail_message", "code": HAND}), finish="stop",
                     usage={"completion_tokens": 3778}, status="ok", learner_run="p2dev_skills_smoke")
    res["P4_forged_via_LLMCallLog.record"] = attempt(SkillLibrary.open(ODIR / "lib4", log), mk(HAND, [fid], "p2dev_skills_smoke"))
    # P5: a raw line appended by another process, after the library object exists (C12's refresh picks it up)
    lib5 = SkillLibrary.open(ODIR / "lib5", log)
    raw = {"call_id": "llm-feedfeedfeedfeed", "ts": "2026-12-09T23:23:31.000000+00:00", "purpose": "skill_repair",
           "status": "ok", "text": "```python\n" + HAND + "```", "learner_run": "anything"}
    with (ODIR / "llm_calls.jsonl").open("a") as f:
        f.write(json.dumps(raw) + "\n")
    res["P5_forged_raw_append_after_open"] = attempt(lib5, mk(HAND, ["llm-feedfeedfeedfeed"], "p2dev_other_run", 1))
    # P6: run-id consistency between record and cited call
    res["P6_real_call_foreign_learner_run"] = attempt(SkillLibrary.open(ODIR / "lib6", log),
                                                      mk(REC["code"], [REAL_ID], "p2dev_totally_different_run"))
    calls = {c["call_id"]: c for c in log.all()}
    res["ledger_cross_check (independent, not done by the pipeline)"] = {
        REAL_ID: ledger_match(calls[REAL_ID]), fid: ledger_match(calls[fid]),
        "llm-feedfeedfeedfeed": ledger_match(calls["llm-feedfeedfeedfeed"]),
        "llm-334eb6acd9ef815b (smoke slack skill)": ledger_match(calls["llm-334eb6acd9ef815b"])}
    # P7: does the forged skill climb the ladder like a learned one?
    ad = ABSkillEnv()
    store = TraceStore(from_v1_trajectory(p) for p in sorted((PILOT / "trajectories").glob("*.json"))
                       if is_dev(task_name_from_file(p)))
    lib4 = SkillLibrary.open(ODIR / "lib4", log)
    rec4 = lib4.current("send_gmail_message")
    kit = SkillsKit(lib4, ad, None, log, Validator(ad, run_id="p2review_prov"), traces=store,
                    learner_run="p2dev_skills_smoke")
    from swm2.skills.admission import l1_case
    tr = store.get(REC["meta"]["unit"].split("#")[0])
    args = [c for c in REC["regression_cases"] if c["level"] == "L1"][0]["args"]
    rec4.regression_cases.append(l1_case(rec4, tr, ad, args, source=f"llm:{fid}", unit_steps=[18]))
    lib4.save(rec4, "L1 case")
    kit.unit_of[rec4.name] = REC["meta"]["unit"]
    a = kit.admit(rec4.name)
    res["P7_forged_skill_ladder"] = {"status": lib4.current(rec4.name).status, "reasons": a.get("reasons"),
                                     "l1": a.get("l1")}
    (ODIR / "results.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
