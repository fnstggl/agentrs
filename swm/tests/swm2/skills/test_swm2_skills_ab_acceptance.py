"""The free acceptance tests of P2_skills_diagnosis §4.6 on AutomationBench DEVELOPMENT tasks (AB venv only).

Inputs, all from the AB pilot (results/ab_pilot_swm_s0; every task in it is a development task):
* the 6 pilot skills -- written by the pilot's learner LLM (DeepSeek Flash), taken from the pilot's stored artefact
  memory/final/swm.json and imported with v1-artefact provenance (v1_pilot.py). They are LLM-written FIXTURES,
  not skills learned by swm2;
* their 3 source trajectories (learn episodes 3, 5 and 12);
* replay arguments: the analyst reconstruction of the diagnosis (archaeology/raw/P2_skills/replay_gate.py CASES)
  -- labelled ANALYST FIXTURE; their literal provenance in the trace is checked (``ground_args``);
* L2 arguments on other dev tasks: labelled ANALYST FIXTURE (robustness_probes.py P3), proposed through the
  ``FixtureArgProposer`` interface an LLM proposer also implements.

Admission decisions use agent-visible evidence only; the harness diff appears only in the audit log, whose
agreement with the verdicts is checked here as a reported metric.

Run:  PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python -m pytest tests/swm2/skills -q
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

pytest.importorskip("automationbench")

from swm.skills import SkillRuntime  # noqa: E402  (v1, read-only use: parity baseline)
from swm2.skills import AuditLog, LLMCallLog, SkillLibrary, Validator, admit, discover, static_gate  # noqa: E402
from swm2.skills.ab import ABSkillEnv, ReservedTaskError, dev_row, dev_rows, reservation  # noqa: E402
from swm2.skills.admission import FixtureArgProposer, l1_case, l2_case_from_proposer  # noqa: E402
from swm2.skills.capture import from_v1_trajectory  # noqa: E402
from swm2.skills.dialect import dictify_bodies  # noqa: E402
from swm2.skills.generalize import ground_args  # noqa: E402
from swm2.skills.record import Provenance, RegressionCase, SkillRecord  # noqa: E402
from swm2.skills.sandbox_exec import EffectBroker, run_sandboxed  # noqa: E402
from swm2.skills.v1_pilot import import_all  # noqa: E402

TRACK = Path(__file__).resolve().parents[3]
RUN = TRACK / "results" / "ab_pilot_swm_s0"
LEDGER = TRACK / "results" / "cost_ledger.jsonl"
from swm3_backends import executor_ok  # noqa: E402  (capability probe, not a platform check)

pytestmark = pytest.mark.skipif(
    not executor_ok() or not (RUN / "memory" / "final" / "swm.json").exists(),
    reason="no skill executor backend can run here, or pilot artefacts absent"
)

# ANALYST FIXTURE: replay arguments reconstructed by the diagnosis (replay_gate.py CASES), with their trace steps
CASES = {
    "select_actionable_email": ("learn_0003_operations_asana_fire_drill",
                                {"sender": "facilities", "topic": "fire drill", "policy_spreadsheet": "ss_ops_policy",
                                 "policy_range": "Email Processing Rules!A1:Z200"}),
    "file_asana_task": ("learn_0003_operations_asana_fire_drill",
                        {"project_gid": "proj_facilities", "workspace": "ws_ops", "section_name": "February",
                         "task_name": "Monthly Fire Drill Checklist - February", "due_on": "2026-02-18",
                         "tag_name": "Compliance"}),
    "add_emails_to_google_ads_user_list": ("learn_0005_marketing_google_ads_high_intent_list_from_hubspot",
                                           {"customer_id": "acc_1",
                                            "list_resource_name": "customers/acc_1/userLists/list_hi",
                                            "emails": ["ivy@north.example.com", "dana@peak.example.com"]}),
    "sync_hubspot_contacts_to_google_ads_list": ("learn_0005_marketing_google_ads_high_intent_list_from_hubspot",
                                                 {"customer_id": "acc_1", "list_name": "High Intent",
                                                  "min_lead_score": 80, "exclude_demo_requested": True}),
    "create_verified_gmail_draft": ("learn_0012_support_intercom_auto_response_drafts",
                                    {"to_email": "amy@acme.com", "subject": "Billing question about plan upgrade",
                                     "body": "Thank you for reaching out about billing. Our billing team will review "
                                             "your account within 24 hours.\n\nBatch Reference: AUTO-RESP-20260210"}),
    "draft_intercom_auto_responses": ("learn_0012_support_intercom_auto_response_drafts",
                                      {"spreadsheet_id": "ss_templates", "template_tab_keyword": "topic",
                                       "config_tab_keyword": "config"}),
}
ORDER = ["select_actionable_email", "file_asana_task", "add_emails_to_google_ads_user_list",
         "create_verified_gmail_draft", "sync_hubspot_contacts_to_google_ads_list", "draft_intercom_auto_responses"]
# ANALYST FIXTURE: L2 arguments on the other dev tasks named in diagnosis §1.4 (robustness_probes.py P3)
L2_FIXTURE = {
    ("create_verified_gmail_draft", "sales.create_important_draft"):
        {"to_email": "board@example.com", "subject": "Q4 2025 Results Summary",
         "body": "Q4 2025 results summary (analyst fixture body)."},
    ("create_verified_gmail_draft", "hr.offer_letter_generation"):
        {"to_email": "hiring.manager@example.com", "subject": "Offer letter for review",
         "body": "Offer letter draft for review (analyst fixture body)."},
    ("file_asana_task", "operations.contractor_onboarding_workflow"):
        {"project_gid": "proj_onboarding", "workspace": "ws_hr", "section_name": "New Contractors",
         "task_name": "<contractor name>", "due_on": "2026-02-16", "tag_name": None},
    ("file_asana_task", "operations.sheets_asana_approved_request"):
        {"project_gid": "proj_facilities", "workspace": "ws_ops", "section_name": "Backlog",
         "task_name": "<request>", "due_on": "2026-02-10", "tag_name": None},
}


@pytest.fixture(scope="module")
def pilot(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ab")
    ad = ABSkillEnv()
    lib = SkillLibrary.open(tmp / "lib", LLMCallLog(tmp / "calls.jsonl"), allow_fake=True)   # mechanics mode
    audit = AuditLog(tmp / "audit.jsonl")
    val = Validator(ad, run_id="p2dev_skills_free", audit=audit, audit_reference=True)
    recs = {r.name: r for r in import_all(RUN, ledger=LEDGER)}
    traces, results, v1_gate, prov = {}, {}, {}, {}
    proposer = FixtureArgProposer(L2_FIXTURE)
    for name in ORDER:
        rec = recs[name]
        stem, args = CASES[name]
        tr = from_v1_trajectory(RUN / "trajectories" / f"{stem}.json")
        traces[name] = tr
        v1_gate[name] = static_gate(rec.code, name, ad, namespace="v1", mode="v1", param_docs=rec.meta["v1_params"],
                                    callable_skills={r.name: r for r in lib.admitted()})
        lib.propose(rec)
        prov[name], ungrounded = ground_args(args, tr, skill_doc=json.dumps(rec.meta["v1_params"]) + rec.doc)
        assert ungrounded == [], (name, ungrounded)
        rec.regression_cases.append(l1_case(rec, tr, ad, args, source="analyst-fixture:replay_gate.py CASES",
                                            require_all=False, arg_provenance=prov[name]))
        l2 = [l2_case_from_proposer(rec, proposer, ad, inst) for (n, inst) in L2_FIXTURE if n == name] \
            if name == "create_verified_gmail_draft" else []
        results[name] = admit(lib, rec, val, traces=[tr], mode="v1", namespace="swm2", l2_cases=l2)
    return {"ad": ad, "lib": lib, "val": val, "audit": audit, "recs": recs, "traces": traces, "results": results,
            "v1_gate": v1_gate, "tmp": tmp}


def test_dev_only_and_reserved_names_refused():
    reserved, dev = reservation()
    assert reserved and dev and not (reserved & dev)
    loaded = set()
    for dom in ("sales", "marketing", "operations", "support", "finance", "hr"):
        loaded |= set(dev_rows(dom))
    assert loaded and not (loaded & reserved)
    with pytest.raises(ReservedTaskError):
        dev_row(sorted(reserved)[0])


def test_gate_rejects_next_in_v1_namespace_and_accepts_in_swm2(pilot):
    rep = pilot["v1_gate"]["draft_intercom_auto_responses"]
    assert not rep.passed and any("'next'" in r and "v1 skill runtime" in r for r in rep.rejections)
    s = pilot["results"]["draft_intercom_auto_responses"].gate
    assert s["passed"] and not any("next" in r for r in s["rejections"])


def test_gate_holds_memorised_literals_of_1_and_4(pilot):
    r1 = pilot["results"]["select_actionable_email"]
    r4 = pilot["results"]["sync_hubspot_contacts_to_google_ads_list"]
    h1 = " ".join(r1.gate["holds"])
    h4 = " ".join(r4.gate["holds"])
    assert all(x in h1 for x in ("DO NOT ACTION", "DRAFT", "SUPERSEDED"))
    assert all(x in h4 for x in ("competitor", "duplicate", "test account"))
    assert r1.status == "candidate" and r4.status == "candidate"           # held, though L1 ran
    assert r4.gate["uses"] == ["add_emails_to_google_ads_user_list"]      # composite of #3
    # #6's literal key comes from the task text, so it is not held
    assert not pilot["results"]["draft_intercom_auto_responses"].gate["holds"]


def test_L1_request_equivalence_verdicts(pilot):
    res = pilot["results"]
    lib = pilot["lib"]
    for name in ("add_emails_to_google_ads_user_list", "draft_intercom_auto_responses"):
        assert lib.current(name).status == "admitted_L1", (name, res[name].summary())
    assert lib.current("create_verified_gmail_draft").status == "admitted_L2"      # L1, then L2 below
    # #2: the create body lacks `tags`, which the episode sent -> L1 fails with a field-level diff
    l1 = res["file_asana_task"].l1[0]
    assert l1.verdict == "fail" and any("tags" in r and "missing" in r for r in l1.reasons)
    assert lib.current("file_asana_task").status == "candidate"
    # #6 with `next` provided: 16 actions, all 6 episode writes reproduced, the 3 draft read-backs hold
    l6 = res["draft_intercom_auto_responses"].l1[0]
    assert l6.verdict == "pass" and len(l6.actions) == 16 and l6.equivalence["matched"] == 6
    assert len(l6.readbacks) == 3 and all(r["holds"] for r in l6.readbacks)
    # #3 passes request equivalence (an omitted option flag is reported, not failed)
    l3 = res["add_emails_to_google_ads_user_list"].l1[0]
    assert l3.verdict == "pass" and l3.equivalence["matched"] == 3 and l3.equivalence["flags"]
    # #1 is read-only: L1 ran clean, admission blocked by its literals only
    assert res["select_actionable_email"].l1[0].verdict == "pass"


def test_readback_posts_for_5_and_slack_unit(pilot):
    ad = pilot["ad"]
    l5 = pilot["results"]["create_verified_gmail_draft"].l1[0]
    assert l5.verdict == "pass" and l5.readbacks and all(r["holds"] for r in l5.readbacks)
    # the Slack unit: a chat.postMessage write of a pilot learn trajectory, replayed alone on a fresh instance
    traces = [from_v1_trajectory(p) for p in sorted((RUN / "trajectories").glob("learn_*.json"))]
    units = [u for u in discover(traces, ad) if u.catalogue_id == "slack.chat.postMessage"]
    assert units, "no Slack unit in the pilot learn trajectories"
    u = units[0]
    tr = next(t for t in traces if t.trace_id == u.trace_id)
    st = next(s for s in tr.steps if s.i == u.write_step)
    random.seed(1)
    env, _ = ad.make(tr.instance_ref)
    ok, obs = env.execute(st.action, st.args)
    probes = ad.readback_probes(st.action, st.args, obs)
    assert ok and probes and all(p.run(env.execute)["holds"] for p in probes)
    # negative control: the same probe for a text that was never posted does not hold
    body = st.args.get("body")
    body = json.loads(body) if isinstance(body, str) else dict(body or {})
    bogus = ad.readback_probes(st.action, {**st.args, "body": {**body, "text": "never posted"}}, obs)
    assert bogus and not any(p.run(env.execute)["holds"] for p in bogus)


def test_L2_unit_skills_on_other_dev_tasks(pilot):
    lib, val = pilot["lib"], pilot["val"]
    r5 = pilot["results"]["create_verified_gmail_draft"]
    assert {c.instance_ref for c in r5.l2} == {"sales.create_important_draft", "hr.offer_letter_generation"}
    assert all(c.verdict == "pass" and c.readbacks and all(x["holds"] for x in c.readbacks) for c in r5.l2)
    assert lib.current("create_verified_gmail_draft").route_default == "execute"
    # #2 runs on its two other dev tasks; without a reference request or a read-back the verdict is inconclusive
    rec2 = lib.current("file_asana_task")
    for inst in ("operations.contractor_onboarding_workflow", "operations.sheets_asana_approved_request"):
        case = RegressionCase(f"L2:{inst}", inst, L2_FIXTURE[("file_asana_task", inst)], "L2", "analyst-fixture",
                              {}, [], False)
        r = val.run_case(rec2, case, {rec2.name: rec2.code})
        assert r.ok and r.verdict == "inconclusive", (inst, r.reasons, r.error)


def test_P1_dict_body_rewrite_of_2_passes_punctuation(pilot):
    ad, lib = pilot["ad"], pilot["lib"]
    v1 = lib.get("file_asana_task", 1)
    new_code, done, left = dictify_bodies(v1.code)
    assert done and not left
    derived = SkillRecord("file_asana_task", 2, new_code, doc=v1.doc, signature=v1.signature,
                          tool_schema=v1.tool_schema, effects=v1.effects,
                          provenance=Provenance(v1.provenance.learner_run, v1.provenance.source_transitions, [],
                                                "derived", v1.record_id, "dictify_bodies"),
                          meta={**v1.meta, "origin": "derived"})
    lib.propose(derived)                                   # verified: re-applying the transform reproduces the code
    rep = static_gate(derived.code, derived.name, ad, mode="v1", param_docs=v1.meta["v1_params"])
    assert rep.passed and not rep.failed("bodies")
    base = dict(CASES["file_asana_task"][1])
    for name in ('Fire drill "B" wing', "Fire drill\nsecond line"):
        out = {}
        for label, code in (("v1", v1.code), ("dict", derived.code)):
            random.seed(1)
            env, _ = ad.make("operations.asana_fire_drill")
            broker = EffectBroker(env.execute, [e.key for e in rep.effects], key_fn=ad.action_key,
                                  is_write=ad.is_write)
            run = run_sandboxed({"file_asana_task": code}, "file_asana_task", {**base, "task_name": name}, broker)
            out[label] = (run, broker)
        assert not out["v1"][0].ok and "Invalid JSON" in out["v1"][0].error            # the pilot's P1 failure
        run, broker = out["dict"]
        assert run.ok, run.error
        create = next(x for x in broker.log if x["key"] == "POST app.asana.com/api/1.0/tasks")
        sent = create["args"]["body"]
        sent = sent if isinstance(sent, dict) else json.loads(sent)
        assert json.dumps(sent).count(json.dumps(name)[1:-1]) == 1


def _endpoint(ad, key: str) -> str:
    """Catalogue id of an action key (generated ids such as a fresh draft id differ between two runs)."""
    if " " not in key:
        return key
    ids = [e.id for e in ad.catalogue().match(*key.split(" ", 1))]
    return ids[0] if len(ids) == 1 else key


def test_broker_parity_6_of_6(pilot):
    """Sandboxed (EffectBroker, v1 namespace) vs in-process v1 SkillRuntime: same success flag, same action-key
    sequence and the same end state (end state compared through the audit view: an analyst check, not admission)."""
    ad = pilot["ad"]
    recs = pilot["recs"]
    sources_all = {n: r.code for n, r in recs.items()}
    gates = {n: static_gate(r.code, n, ad, mode="v1", param_docs=r.meta["v1_params"],
                            callable_skills={m: SkillRecord(m, 1, recs[m].code, status="admitted_L1",
                                                            effects=static_gate(recs[m].code, m, ad, mode="v1",
                                                                                param_docs=recs[m].meta["v1_params"]).effects)
                                             for m in recs if m != n}) for n, r in recs.items()}
    same = 0
    for name in ORDER:
        stem, args = CASES[name]
        ref = from_v1_trajectory(RUN / "trajectories" / f"{stem}.json").instance_ref
        random.seed(1)
        env_a, _ = ad.make(ref)
        ra = SkillRuntime(lambda n, x: env_a.execute(n, x), sources_all).run(name, dict(args))
        random.seed(1)
        env_b, _ = ad.make(ref)
        broker = EffectBroker(env_b.execute, [e.key for e in gates[name].effects], key_fn=ad.action_key,
                              is_write=ad.is_write)
        rb = run_sandboxed(sources_all, name, dict(args), broker, namespace="v1")
        keys_a = [_endpoint(ad, ad.action_key(a["action"], a["args"])) for a in ra.actions]
        keys_b = [_endpoint(ad, x["key"]) for x in broker.log]
        same += (ra.ok == rb.ok and keys_a == keys_b and
                 ad.audit_snapshot(env_a) == ad.audit_snapshot(env_b))
        if name == "draft_intercom_auto_responses":
            assert not ra.ok and not rb.ok and "next" in ra.error and "next" in rb.error
    assert same == 6


def test_audit_channel_separate_and_agreeing(pilot):
    rows = pilot["audit"].rows()
    assert rows and all("skill_diff" in r for r in rows)
    ag = pilot["audit"].agreement()
    assert ag["n"] >= 6 and ag["disagreements"] == [], ag
    # evidence items carry only the audit id, never the harness diff
    for r in pilot["lib"].records():
        for e in r.evidence:
            assert set(e.audit) <= {"audit_id"}
