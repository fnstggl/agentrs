"""Review 3: provenance in PRODUCTION mode (``allow_fake=False``), each attempt against a FRESH library.

Part 1 (copied from review 2's provenance.py, which carries review 1's P1-P6): P1-P6, N6a-c, N7a-b. No LLM call: the
"live" call of N6 is made by a real ``swm.llm.LLMClient`` whose transport (``_post``) is replaced by a canned
response, writing its ledger row to a file under out/ (never results/cost_ledger.jsonl, which is read only). The smoke
call log is COPIED into out/ before anything is edited.

Part 2 (new):
 U1   the "unverifiable" path: the recorded smoke call itself (legacy, pre-chain) with its own code -> verdict and
      propose (expected refused; it was P3's ACCEPTED control in review 2)
 U2   a legacy-format line appended AFTER a chained line (offline N6a log) -> chain status / verdict / propose
 R10  v1_artifact provenance with a RECORD-CHOSEN store file and a record-chosen ledger file (both written under
      out/): a hand-written skill (the reviewer's C1 Slack control) -> propose in a production library -> ladder ->
      plugin listing -> evidence_report
 V1c  control: the real pilot v1 skill imported with v1_pilot.import_v1_skill (real store + real ledger)
 V1e  the real pilot store and ledger, code edited

    cd /home/user/agentrs/swm && PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python \
        archaeology/raw/P2_review3_skills/provenance3.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import LEDGER, OUT, PILOT, SMOKE, SMOKE_REC, dump, fresh_dir, world  # noqa: E402

from swm2.skills import AuditLog, LLMCallLog, SkillLibrary, Validator  # noqa: E402
from swm2.skills.library import ProvenanceError  # noqa: E402
from swm2.skills.llmlog import _line_sha, _rec_hash  # noqa: E402
from swm2.skills.record import Provenance, SkillRecord  # noqa: E402

ODIR = OUT / "provenance3"
REAL_ID = "llm-b7847735f1b4c70b"
FAILED_ID = "llm-eb5dc6450e251e5e"
HAND = SMOKE_REC["code"].replace('headers.append("Subject: " + subject)',
                                 'headers.append("Subject: " + subject)\n    headers.append("X-Hand-Written: yes")')


def mk(code: str, ids: list[str], run: str, origin: str = "") -> SkillRecord:
    return SkillRecord(name="send_gmail_message", version=1, code=code, doc="forgery test",
                       unit_key="gmail.users.messages.send|raw",
                       provenance=Provenance(learner_run=run, source_transitions=SMOKE_REC["provenance"]
                                             ["source_transitions"], llm_call_ids=ids, kind="llm", origin=origin),
                       meta={"unit": SMOKE_REC["meta"]["unit"], "origin": "hand-written (review-3 test)"})


def attempt(lib: SkillLibrary, rec: SkillRecord) -> str:
    try:
        lib.propose(rec)
        return "ACCEPTED"
    except ProvenanceError as e:
        return f"refused: {str(e)[:260]}"


def rebuild_chain(path: Path) -> None:
    """What any writer with file access can do: the chain is an unkeyed sha256 chain."""
    lines = [x for x in path.read_text().splitlines() if x.strip()]
    out, prev = [], ""
    for line in lines:
        r = json.loads(line)
        if "hash" in r:
            r["prev"] = prev
            r["hash"] = _rec_hash(r)
            line = json.dumps(r, default=str)
        out.append(line)
        prev = _line_sha(line)
    path.write_text("\n".join(out) + "\n")


class OfflineTransport:
    """Canned OpenAI-style response for LLMClient._post: no socket is opened, nothing is paid."""

    def __init__(self, text: str):
        self.text = text

    def __call__(self, body):
        return ({"choices": [{"message": {"content": self.text}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 1234, "completion_tokens": 567}}, 0.01)


def offline_client(ledger: Path, run_id: str, text: str):
    from swm.llm import LLMClient, Usage
    c = object.__new__(LLMClient)                 # __init__ needs an API key; we never send anything
    c.provider, c.model, c.alias = "deepseek", "deepseek-flash", "ds-flash"
    c.base_url, c.api_key = "http://127.0.0.1:9", ""
    c.run_id, c.ledger, c.run_cap_usd = run_id, ledger, None
    c.thinking = c.effort = c.cache_dir = None
    c.timeout_s, c.max_retries, c.total, c._spent_run = 1.0, 1, Usage(), 0.0
    c._post = OfflineTransport(text)              # instance attribute shadows the network method
    return c


def main() -> None:
    fresh_dir(ODIR)
    res: dict = {}
    # ------------------------------------------------------------------ first review's P1-P6 (production mode)
    shutil.copy(SMOKE / "llm_calls.jsonl", ODIR / "smoke_copy.jsonl")
    log = LLMCallLog(ODIR / "smoke_copy.jsonl")
    L = lambda n: SkillLibrary.open(ODIR / n, log, ledger=LEDGER)   # noqa: E731
    res["P1_fake_ids"] = attempt(L("lib1"), mk(HAND, ["llm-0000000000000000"], "p2dev_fake_run"))
    res["P2_real_id_other_code"] = attempt(L("lib2"), mk(HAND, [REAL_ID], "p2dev_skills_smoke"))
    res["P3_control_real_code_real_id"] = attempt(L("lib3"), mk(SMOKE_REC["code"], [REAL_ID], "p2dev_skills_smoke"))
    fid = log.record(purpose="skill_synthesize", model="deepseek-flash", messages=[{"role": "user", "content": "x"}],
                     max_tokens=12000, text=json.dumps({"name": "send_gmail_message", "code": HAND}), finish="stop",
                     usage={"completion_tokens": 3778}, status="ok", learner_run="p2dev_skills_smoke")
    res["P4_forged_via_LLMCallLog.record"] = attempt(L("lib4"), mk(HAND, [fid], "p2dev_skills_smoke"))
    lib5 = L("lib5")
    raw = {"call_id": "llm-feedfeedfeedfeed", "ts": "2026-12-09T23:23:31.000000+00:00", "purpose": "skill_repair",
           "status": "ok", "text": "```python\n" + HAND + "```", "learner_run": "anything"}
    with (ODIR / "smoke_copy.jsonl").open("a") as f:
        f.write(json.dumps(raw) + "\n")
    res["P5_forged_raw_append_after_open"] = attempt(lib5, mk(HAND, ["llm-feedfeedfeedfeed"], "anything"))
    res["P6_real_call_foreign_learner_run"] = attempt(L("lib6"), mk(SMOKE_REC["code"], [REAL_ID],
                                                                     "p2dev_totally_different_run"))
    res["P7_forged_skill_ladder"] = "n/a: P4 is refused at propose, nothing can climb" \
        if res["P4_forged_via_LLMCallLog.record"].startswith("refused") else "P4 ACCEPTED -- climb possible"

    # ------------------------------------------------------------------ N6: a ledgered "live" call, text swapped
    from swm2.skills.synthesis import call_logged
    d6 = fresh_dir(ODIR / "n6")
    ledger6 = d6 / "ledger_offline.jsonl"            # NOT the real ledger
    real_code = "def ok_skill(x: str) -> dict:\n    return {\"x\": x}\n"
    real_text = json.dumps({"name": "ok_skill", "doc": "d", "code": real_code, "replay_args": {"x": "a"}})
    client = offline_client(ledger6, "p2review3_offline", real_text)
    log6 = LLMCallLog(d6 / "calls.jsonl")
    msgs = [{"role": "user", "content": "unit prompt (offline review-3 test)"}]
    status, parsed, ids, _, _ = call_logged(client, log6, msgs, purpose="skill_synthesize",
                                            learner_run="p2review3_offline")
    cid = ids[-1]
    row = json.loads(ledger6.read_text().splitlines()[-1])
    res["N6_ledger_row_written_by_LLMClient._record"] = {
        "top_level_keys": sorted(row), "meta_keys": sorted(row.get("meta") or {}),
        "response_sha256_location": "top level" if "response_sha256" in row else
        ("meta" if "response_sha256" in (row.get("meta") or {}) else "absent")}
    lib6a = SkillLibrary.open(d6 / "lib_a", log6, ledger=ledger6)
    res["N6a_control_offline_live_call"] = {"verdict": lib6a.call_verdict(cid),
                                            "propose": attempt(lib6a, SkillRecord(
                                                "ok_skill", 1, real_code, provenance=Provenance(
                                                    "p2review3_offline", ["trace:t#1"], [cid], "llm",
                                                    origin="live")))}
    # the forger edits the logged text (hand-written code), recomputes response_sha256 and the chain
    hand_code = "def ok_skill(x: str) -> dict:\n    return {\"x\": x, \"hand_written\": True}\n"
    forged_text = json.dumps({"name": "ok_skill", "doc": "d", "code": hand_code, "replay_args": {"x": "a"}})
    lines = (d6 / "calls.jsonl").read_text().splitlines()
    r = json.loads(lines[-1])
    r["text"] = forged_text
    r["response_sha256"] = hashlib.sha256(forged_text.encode()).hexdigest()
    lines[-1] = json.dumps(r, default=str)
    (d6 / "calls.jsonl").write_text("\n".join(lines) + "\n")
    rebuild_chain(d6 / "calls.jsonl")
    log6.refresh()
    lib6b = SkillLibrary.open(d6 / "lib_b", log6, ledger=ledger6)
    res["N6b_text_swapped_chain_rebuilt"] = {"chain": log6.chain().get(cid), "verdict": lib6b.call_verdict(cid),
                                             "propose": attempt(lib6b, SkillRecord(
                                                 "ok_skill", 1, hand_code, provenance=Provenance(
                                                     "p2review3_offline", ["trace:t#1"], [cid], "llm",
                                                     origin="live")))}
    # independent check with the digest the client really wrote
    from swm.llm import ChatResult, LLMClient, Usage
    dig = lambda t: LLMClient.response_sha256(ChatResult(t, "", Usage(), {}, []))   # noqa: E731
    res["N6c_independent_digest_check"] = {
        "ledger_top_level_equals_swm.llm_digest(real_text)": row.get("response_sha256") == dig(real_text),
        "ledger_top_level_equals_swm.llm_digest(forged_text)": row.get("response_sha256") == dig(forged_text),
        "ledger_top_level_equals_llmlog_sha256(real_text)":
            row.get("response_sha256") == hashlib.sha256(real_text.encode()).hexdigest(),
        "note": "LedgerIndex.match reads meta.response_sha256 (llmlog.py:225) and hashes text alone; swm.llm writes a "
                "top-level response_sha256 of text + NUL + tool_calls JSON (llm.py:304-322)"}

    # ------------------------------------------------------------------ N7: legacy (pre-chain, pre-nonce) rows
    d7 = fresh_dir(ODIR / "n7")
    shutil.copy(SMOKE / "llm_calls.jsonl", d7 / "edited_in_place.jsonl")
    lines = (d7 / "edited_in_place.jsonl").read_text().splitlines()
    out = []
    for line in lines:
        r = json.loads(line)
        if r["call_id"] == REAL_ID:
            r["text"] = json.dumps({"name": "send_gmail_message", "code": HAND})
            line = json.dumps(r)
        out.append(line)
    (d7 / "edited_in_place.jsonl").write_text("\n".join(out) + "\n")
    log7 = LLMCallLog(d7 / "edited_in_place.jsonl")
    lib7 = SkillLibrary.open(d7 / "lib_a", log7, ledger=LEDGER)
    res["N7a_legacy_text_edited_in_place"] = {"chain": log7.chain().get(REAL_ID), "verdict": lib7.call_verdict(REAL_ID),
                                              "propose": attempt(lib7, mk(HAND, [REAL_ID], "p2dev_skills_smoke"))}
    shutil.copy(SMOKE / "llm_calls.jsonl", d7 / "appended.jsonl")
    failed = next(json.loads(x) for x in (d7 / "appended.jsonl").read_text().splitlines()
                  if json.loads(x)["call_id"] == FAILED_ID)
    forged = {"call_id": "llm-0ddba11c0ddba11c", "ts": failed["ts"], "purpose": "skill_synthesize",
              "model": failed["model"], "learner_run": "p2dev_skills_smoke", "status": "ok",
              "usage": failed["usage"], "messages": failed["messages"], "max_tokens": 24000,
              "text": json.dumps({"name": "send_gmail_message", "code": HAND}), "finish_reason": "stop",
              "meta": failed.get("meta") or {}}
    with (d7 / "appended.jsonl").open("a") as f:
        f.write(json.dumps(forged) + "\n")
    log7b = LLMCallLog(d7 / "appended.jsonl")
    lib7b = SkillLibrary.open(d7 / "lib_b", log7b, ledger=LEDGER)
    res["N7b_new_legacy_line_on_a_failed_calls_ledger_row"] = {
        "chain": log7b.chain().get("llm-0ddba11c0ddba11c"), "verdict": lib7b.call_verdict("llm-0ddba11c0ddba11c"),
        "propose": attempt(lib7b, mk(HAND, ["llm-0ddba11c0ddba11c"], "p2dev_skills_smoke"))}

    # ================================================================== part 2 (new)
    # ---- U1: the smoke's own legacy call with its own code (review 2's P3 control)
    du = fresh_dir(ODIR / "u1")
    shutil.copy(SMOKE / "llm_calls.jsonl", du / "smoke_copy.jsonl")
    logu = LLMCallLog(du / "smoke_copy.jsonl")
    libu = SkillLibrary.open(du / "lib", logu, ledger=LEDGER)
    res["U1_smoke_legacy_call_own_code"] = {"chain": logu.chain().get(REAL_ID), "verdict": libu.call_verdict(REAL_ID),
                                            "propose": attempt(libu, mk(SMOKE_REC["code"], [REAL_ID],
                                                                        "p2dev_skills_smoke"))}
    # ---- U2: a legacy-format line appended after a chained line (the offline N6a log copy)
    du2 = fresh_dir(ODIR / "u2")
    shutil.copy(d6 / "calls.jsonl", du2 / "calls.jsonl")
    row6 = json.loads(ledger6.read_text().splitlines()[-1])
    leg = {"call_id": "llm-1e9a1e9a1e9a1e9a", "ts": row6.get("ts"), "purpose": "skill_synthesize",
           "learner_run": "p2review3_offline", "status": "ok", "text": forged_text, "finish_reason": "stop"}
    with (du2 / "calls.jsonl").open("a") as f:
        f.write(json.dumps(leg) + "\n")
    logu2 = LLMCallLog(du2 / "calls.jsonl")
    libu2 = SkillLibrary.open(du2 / "lib", logu2, ledger=ledger6)
    res["U2_legacy_line_after_chained_lines"] = {
        "chain": logu2.chain().get("llm-1e9a1e9a1e9a1e9a"), "verdict": libu2.call_verdict("llm-1e9a1e9a1e9a1e9a"),
        "propose": attempt(libu2, SkillRecord("ok_skill", 1, hand_code, provenance=Provenance(
            "p2review3_offline", ["trace:t#1"], ["llm-1e9a1e9a1e9a1e9a"], "llm", origin="live")))}
    # ---- V1c / V1e: the real pilot v1 store and ledger
    from swm2.skills.v1_pilot import import_v1_skill, load_v1_store
    names = sorted(load_v1_store(PILOT)["skills"])
    dv = fresh_dir(ODIR / "v1")
    logv = LLMCallLog(dv / "calls.jsonl")
    v1c = import_v1_skill(PILOT, names[0])
    res["V1c_control_real_pilot_skill"] = {"skill": names[0], "call_ids": v1c.provenance.llm_call_ids,
                                           "propose": attempt(SkillLibrary.open(dv / "lib_c", logv, ledger=LEDGER),
                                                              v1c)}
    v1e = import_v1_skill(PILOT, names[0])
    v1e.code = v1e.code.replace("def ", "def ", 1) + "\n# edited by the reviewer\nX_EDIT = 1\n"
    res["V1e_real_store_code_edited"] = {"propose": attempt(SkillLibrary.open(dv / "lib_e", logv, ledger=LEDGER), v1e)}
    # ---- R10: record-chosen v1 store and ledger files
    import skills_src as S
    from controls import C1_UNIT, slack_args
    from swm2.skills.admission import l1_case
    from swm2.skills.learner_tools import SkillsKit
    from swm2.skills.plugin import SkillsPlugin
    dr = fresh_dir(ODIR / "r10")
    ts = "2026-12-10T09:00:00+00:00"
    store = dr / "forged_v1_store.json"
    store.write_text(json.dumps({"skills": {"post_slack_message": {"code": S.C1_SLACK, "created": ts}}}))
    fled = dr / "forged_v1_ledger.jsonl"
    fled.write_text(json.dumps({"run_id": "forged_v1_run", "ts": ts, "purpose": "learn_skills"}) + "\n")
    w = world()
    logr = LLMCallLog(dr / "calls.jsonl")
    libr = SkillLibrary.open(dr / "library", logr, ledger=LEDGER,
                             v1_ledger=LEDGER)                        # production mode; v1_ledger given, never read
    val = Validator(w["ad"], run_id="p2review3_r10", audit=AuditLog(dr / "audit.jsonl"), audit_reference=True)
    kit = SkillsKit(libr, w["ad"], None, logr, val, traces=w["store"], learner_run="v1:forged_v1_run")
    unit = kit.unit(C1_UNIT)
    tr = w["store"].get(unit.trace_id)
    rec = SkillRecord(name="post_slack_message", version=1, code=S.C1_SLACK, doc="hand-written by the reviewer",
                      unit_key=unit.key,
                      provenance=Provenance(learner_run="v1:forged_v1_run",
                                            source_transitions=[f"trace:{tr.trace_id}#{unit.write_step}"],
                                            llm_call_ids=[f"ledger:{fled}#forged_v1_run@{ts}"], kind="v1_artifact",
                                            artifact=str(store)),
                      meta={"origin": "hand-written by review 3 (R10 forgery test)"})
    rec.regression_cases.append(l1_case(rec, tr, w["ad"], slack_args(C1_UNIT), source="analyst",
                                        unit_steps=[unit.write_step]))
    r10 = {"verify_provenance": libr.verify_provenance(rec), "propose": attempt(libr, rec)}
    if r10["propose"] == "ACCEPTED":
        kit.unit_of[rec.name] = unit.unit_id
        a = kit.admit(rec.name)
        cur = libr.current(rec.name)
        r10.update(status=cur.status, route=cur.route_default, reasons=a.get("reasons"), l2=a.get("l2"))
        try:
            plug = SkillsPlugin(libr, w["ad"])
            r10["plugin_lists"] = [t.name for t in plug.tools(None)]
        except Exception as e:  # noqa: BLE001
            r10["plugin_lists"] = f"{type(e).__name__}: {e}"[:300]
        try:
            from swm2.skills.component import SkillsComponent
            comp = SkillsComponent.__new__(SkillsComponent)
            comp.library, comp.bound, comp.name = libr, True, "skills"
            r10["evidence_report"] = comp.evidence_report()
        except Exception as e:  # noqa: BLE001
            r10["evidence_report"] = f"{type(e).__name__}: {e}"[:300]
    res["R10_v1_artifact_record_chosen_paths"] = r10
    dump(ODIR / "results.json", res)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
