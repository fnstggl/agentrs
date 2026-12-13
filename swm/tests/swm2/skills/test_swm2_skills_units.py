"""Pure-Python unit tests of swm2.skills (no sandbox, no AutomationBench, no network): signature and schema
generation, the dialect and static gate, request equivalence, the record state machine and the library's provenance
rules (including v1-artefact provenance of the pilot's LLM-written skills, read from the pilot's stored artefacts)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from swm2.skills import (ArgumentError, LLMCallLog, ProvenanceError, SkillLibrary, StatusError, coerce_args,
                         signature_from_source, static_gate)
from swm2.skills.dialect import (NAMESPACES, dictify_bodies, extract_effects, unresolved_names)
from swm2.skills.equivalence import Step, compare, generated_ids, normalised_writes
from swm2.skills.record import SkillRecord, check_transition, route_for, Effect
from swm2.skills.v1_pilot import import_all, import_v1_skill

from swm2_skills_toy import ToyAdapter

TRACK = Path(__file__).resolve().parents[3]
PILOT = TRACK / "results" / "ab_pilot_swm_s0"
LEDGER = TRACK / "results" / "cost_ledger.jsonl"
needs_pilot = pytest.mark.skipif(not (PILOT / "memory" / "final" / "swm.json").exists(), reason="pilot artefacts absent")


# ----------------------------------------------------------------------------------------------- signature
def test_schema_from_annotations_and_coercion():
    code = '''def f(ids: list[str], n: int, flag: bool = False, note: str | None = None, mode: str = "a") -> dict:
    return {}
'''
    sig = signature_from_source(code, "f")
    s = sig.json_schema()
    assert s["properties"]["ids"] == {"type": "array", "items": {"type": "string"}}
    assert s["properties"]["flag"] == {"type": "boolean", "default": False}
    assert s["properties"]["note"]["type"] == ["string", "null"]
    assert s["required"] == ["ids", "n"] and s["additionalProperties"] is False
    assert coerce_args(sig, {"ids": ["a"], "n": "80", "flag": "false"}) == \
        {"ids": ["a"], "n": 80, "flag": False, "note": None, "mode": "a"}          # "false" is False (P2)
    with pytest.raises(ArgumentError):
        coerce_args(sig, {"ids": "abc", "n": 1})                                   # no per-character split (P2)
    with pytest.raises(ArgumentError):
        coerce_args(sig, {"ids": [], "n": 1, "extra": 1})
    with pytest.raises(Exception):
        signature_from_source("def g(x):\n    return x\n", "g")                    # untyped parameter (swm2)


@needs_pilot
def test_pilot_schema_types_from_v1_param_docs():
    """§4.6: schema generation types `emails` as array<string> and `exclude_demo_requested` as boolean (the v1
    adapter made both strings)."""
    recs = {r.name: r for r in import_all(PILOT, ledger=LEDGER)}
    emails = recs["add_emails_to_google_ads_user_list"].tool_schema["properties"]["emails"]
    assert emails["type"] == "array" and emails["items"] == {"type": "string"}
    demo = recs["sync_hubspot_contacts_to_google_ads_list"].tool_schema["properties"]["exclude_demo_requested"]
    assert demo["type"] == "boolean"
    a = coerce_args(recs["sync_hubspot_contacts_to_google_ads_list"].signature,
                    {"customer_id": "acc_1", "list_name": "High Intent", "min_lead_score": "80",
                     "exclude_demo_requested": "false"})
    assert a["min_lead_score"] == 80 and a["exclude_demo_requested"] is False
    tag = recs["file_asana_task"].tool_schema
    assert "tag_name" not in tag["required"]                                       # its default is honoured


# ----------------------------------------------------------------------------------------------- dialect / gate
def test_name_resolution_against_exact_runtime():
    code = "def f(xs: list[str]) -> str:\n    it = iter(xs)\n    return json_dumps(next(it))\n"
    assert [n for n, _ in unresolved_names(code, NAMESPACES["v1"], "f")] == ["iter", "json_dumps", "next"]
    assert unresolved_names(code, NAMESPACES["swm2"], "f") == []
    assert unresolved_names("def f():\n    return open('x')\n", NAMESPACES["swm2"], "f") == [("open", 2)]


def test_effect_extraction_and_bodies():
    code = '''def f(cid: str, name: str) -> dict:
    base = "https://ads.example.com/v1/customers/" + cid
    job = call("api_fetch", method="POST", url=base + "/jobs:create", body={"name": name})
    call("api_fetch", method="POST", url=base + "/jobs/" + job["id"] + ":run", body='{"x": "' + name + '"}')
    m = "GET"
    return call("api_fetch", method=m, url="https://" + name + "/x")
'''
    ext = extract_effects(code, "f")
    keys = [e.key for e in ext.effects]
    assert keys == ["POST ads.example.com/v1/customers/{}/jobs:create", "POST ads.example.com/v1/customers/{}/jobs/{}:run"]
    assert [e.body_kind for e in ext.effects] == ["dict", "string"] and ext.effects[0].body_fields == ["name"]
    assert len(ext.unresolved) == 1 and "dynamic method, host or url" in ext.unresolved[0]


def test_dictify_bodies_handles_punctuation():
    code = '''def f(task_name: str) -> dict:
    return call("api_fetch", method="POST", url="https://h.example/tasks", body='{"data": {"name": "' + task_name + '", "n": 1}}')
'''
    new, done, left = dictify_bodies(code)
    assert done and not left and "body={'data': {'name': task_name, 'n': 1}}" in new
    seen = {}

    class Env:
        pass
    # run the rewritten body with a quote and a newline: it stays a dict, so it serialises correctly
    ns: dict = {"call": lambda _a, **kw: seen.update(kw) or kw}
    exec(new, ns)  # noqa: S102 -- test of a pure expression rewrite
    ns["f"]('Fire drill "B" wing\nsecond line')
    assert json.loads(json.dumps(seen["body"]))["data"]["name"] == 'Fire drill "B" wing\nsecond line'


def test_static_gate_toy():
    ad = ToyAdapter()
    ok = '''def send(to: str, subject: str) -> dict:
    return call("send_email", to=to, subject=subject, body="x")
'''
    rep = static_gate(ok, "send", ad)
    # no read-back of its own: request equivalence only (review fix 7), although the environment has a read-back
    assert rep.passed and rep.post_kind == "request-equivalence" and rep.effects[0].catalogue_id == "tool:send_email"
    rb = ok.replace('    return call("send_email", to=to, subject=subject, body="x")',
                    '    r = call("send_email", to=to, subject=subject, body="x")\n'
                    '    back = call("get_message", id=r["id"])\n'
                    '    check(back.get("to") == to, "read back")\n    return r')
    rep = static_gate(rb, "send", ad)
    assert rep.passed and rep.post_kind == "readback", rep.to_dict()
    vac = rb.replace('check(back.get("to") == to, "read back")', 'check(True, "sent")')
    rep = static_gate(vac, "send", ad)
    assert not rep.passed and any("vacuous" in r for r in rep.rejections)        # review fix 7
    own = rb.replace('check(back.get("to") == to, "read back")', 'check(r.get("id") is not None, "sent")')
    rep = static_gate(own, "send", ad)
    assert rep.passed and rep.post_kind == "request-equivalence"                    # the write's own response
    bad = '''def send(to: str) -> dict:
    t = "send_" + "email"
    call(t, to=to)
    return call("launch_rockets")
'''
    rep = static_gate(bad, "send", ad)
    assert not rep.passed
    assert any("dynamic tool name" in r for r in rep.rejections) and any("launch_rockets" in r for r in rep.rejections)
    composite = '''def both(to: str) -> dict:
    return send(to=to, subject="s")
'''
    rep = static_gate(composite, "both", ad)
    assert not rep.passed and any("not defined" in r for r in rep.rejections)        # component not admitted
    adm = SkillRecord("send", 1, ok, status="admitted_L2",
                      effects=[Effect("send_email", catalogue_id="tool:send_email", write=True, post_kind="readback")])
    rep = static_gate(composite, "both", ad, callable_skills={"send": adm})
    assert rep.passed and rep.uses == ["send"] and rep.effects[0].via == "send"     # union of component effects


# ----------------------------------------------------------------------------------------------- equivalence
class _Ad:
    def normalize_request(self, action, args):
        return {"key": action, "action": action, "args": dict(args)}


def test_request_equivalence_generated_ids_flags_and_diffs():
    ad = _Ad()
    ref = [Step("create", {"name": "A", "tags": ["x"], "partial": True}, True, '{"id": "gid-111"}', True, "create"),
           Step("add", {"task": "gid-111", "section": "s1"}, True, '{}', True, "add")]
    same = [Step("create", {"name": "A", "tags": ["x"]}, True, '{"id": "gid-999"}', True, "create"),
            Step("add", {"task": "gid-999", "section": "s1"}, True, '{}', True, "add")]
    e = compare(normalised_writes(same, ad), normalised_writes(ref, ad), require_all=True)
    assert e.ok and e.matched == 2 and e.flags and "partial" in e.flags[0]           # option flag: reported only
    missing = [Step("create", {"name": "A"}, True, '{"id": "gid-5"}', True, "create")]
    e = compare(normalised_writes(missing, ad), normalised_writes(ref, ad), require_all=False)
    assert not e.ok and "args.tags[0] missing" in e.diffs[0]                        # the #2 'tags' finding
    e = compare([], normalised_writes(ref, ad), require_all=False, declares_writes=True)
    assert not e.ok
    # an id generated by a write OUTSIDE the replayed slice reaches the skill as a literal argument: it must stay
    # literal in the reference (smoke finding: a ticket id quoted in an email body was a false mismatch)
    trace = [Step("ticket", {"t": "x"}, True, '{"id": "8750599490"}', True, "ticket"),
             Step("send", {"body": "Ticket ID: 8750599490"}, True, '{"id": "msg-77777"}', True, "send")]
    assert generated_ids(trace)["8750599490"].startswith("<gen:")
    only_send = generated_ids(trace, only={1})
    assert "8750599490" not in only_send and "msg-77777" in only_send
    skill = [Step("send", {"body": "Ticket ID: 8750599490"}, True, '{"id": "msg-1"}', True, "send")]
    ref_unit = normalised_writes([trace[1]], ad, gen=only_send)
    assert compare(normalised_writes(skill, ad), ref_unit, require_all=True).ok
    assert not compare(normalised_writes(skill, ad), normalised_writes([trace[1]], ad, gen=generated_ids(trace)),
                       require_all=True).ok                                     # the old, trace-wide tokenisation


# ----------------------------------------------------------------------------------------------- state machine
def test_state_machine_and_routes():
    check_transition("candidate", "admitted_L1")
    for bad in [("candidate", "admitted_L2"), ("candidate", "trusted"), ("retired", "candidate"),
                ("admitted_L1", "trusted")]:
        with pytest.raises(StatusError):
            check_transition(*bad)
    r = SkillRecord("x", 1, "def x():\n    return 1\n", status="admitted_L2",
                    effects=[Effect("POST a/b", write=True, post_kind="request-equivalence")])
    assert route_for(r) == "advise"                                       # write-only effect: advise until L3
    r.effects[0].post_kind = "readback"
    assert route_for(r) == "execute"
    r.status = "admitted_L1"
    assert route_for(r) == "advise"
    r.status = "candidate"
    assert route_for(r) == "skip"


@needs_pilot
def test_v1_artifact_provenance(tmp_path):
    """The six pilot skills (LLM-written by the pilot's learner; fixtures taken from the pilot's stored artefacts)
    are UNVERIFIABLE in production (review 3, R10: the store and ledger paths are chosen by the record). In
    mechanics mode they enter as candidates; an edited copy, or one claiming another time, is refused."""
    prod = SkillLibrary.open(tmp_path / "prod", LLMCallLog(tmp_path / "p.jsonl"))
    rec = import_v1_skill(PILOT, "create_verified_gmail_draft", ledger=LEDGER)
    assert any("unverifiable" in e for e in prod.verify_provenance(rec))
    with pytest.raises(ProvenanceError, match="unverifiable"):
        prod.propose(rec)
    lib = SkillLibrary.open(tmp_path / "lib", LLMCallLog(tmp_path / "c.jsonl"), allow_fake=True)
    recs = import_all(PILOT, ledger=LEDGER)
    assert len(recs) == 6
    for r in recs:
        assert lib.verify_provenance(r) == [], (r.name, lib.verify_provenance(r))
    rec = import_v1_skill(PILOT, "create_verified_gmail_draft", ledger=LEDGER)
    rec.code = rec.code.replace("drafts", "messages/send")
    with pytest.raises(ProvenanceError, match="differs from the v1 artefact"):
        lib.propose(rec)
    rec = import_v1_skill(PILOT, "create_verified_gmail_draft", ledger=LEDGER)
    rec.provenance.llm_call_ids = [x.replace("09:18:40", "09:18:41") for x in rec.provenance.llm_call_ids]
    with pytest.raises(ProvenanceError, match="cost ledger"):
        lib.propose(rec)
    rec = import_v1_skill(PILOT, "create_verified_gmail_draft", ledger=LEDGER)
    lib.propose(rec)
    assert lib.candidates()[0].name == "create_verified_gmail_draft" and lib.admitted() == []


def test_admission_api_rejects_record_without_learner_provenance(tmp_path):
    """The brief's test: a skill without learner provenance can neither enter nor be promoted."""
    lib = SkillLibrary.open(tmp_path / "lib", LLMCallLog(tmp_path / "c.jsonl"))
    hand = SkillRecord("hand_written", 1, "def hand_written() -> int:\n    return 1\n")
    with pytest.raises(ProvenanceError, match="provenance does not verify"):
        lib.propose(hand)
    assert lib.records() == []


def test_llm_call_log_roundtrip(tmp_path):
    log = LLMCallLog(tmp_path / "c.jsonl")
    cid = log.record(purpose="skill_synthesize", model="fake", messages=[{"role": "user", "content": "x"}],
                     max_tokens=10, text="out", finish="length", status="truncated")
    again = LLMCallLog(tmp_path / "c.jsonl")
    assert again.get(cid)["finish_reason"] == "length" and again.get(cid)["text"] == "out"
