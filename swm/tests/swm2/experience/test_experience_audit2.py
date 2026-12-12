"""Regression tests for the repairs after the independent audit, round 2 (XP2-*), and the surviving mutant E1.

The audit's own reproducers are ``tests/swm2/audit2/test_audit2_experience.py``; these tests pin the RULES the
repairs introduced (so that a later change that weakens one of them fails here, close to the code).
"""
import json

import pytest
from xp_helpers import (PEOPLE, SCOPE, Harness, account, call, ep_note, ep_task, instruction, lookup, raw, search,
                        task_ok)

from swm2.experience import all_experiences, build_raw, experiences_for, raw_from_trace, render
from swm2.experience import decision as D
from swm2.experience.audit import audit
from swm2.experience.backfill import backfill
from swm2.experience.extract import (Attest, doc_lists_name, doc_names_value, error_class_ok, extract, is_slot, keyword_stems,
                                     reusable_part, slug_of, task_key, task_keys)
from swm2.experience.leaks import Evidence, scan
from swm2.experience.serving import RELEVANCE_FLOOR, relevance
from swm2.experience.store import atomic_write_json, job_id
from swm2.knowledge import Repository


def one(instr, calls, score=1.0, n=1):
    return extract(raw(n, instr, calls, score))["experiences"][0]


def problems(rep):
    return {v["problem"] for v in rep["violations"]}


# ------------------------------------------------------------------------------------------------ mutant E1
def test_capitalised_instruction_value_is_a_slot_even_when_the_documentation_attests_it():
    """Mutant E1 (``instruction value kept if structural``) survived the suite: nothing checked that a value the
    TASK names in capitals stays a slot when the documentation gives it as a value of that very argument."""
    p = PEOPLE["a"]
    calls = [search("crm tasks create"), lookup(p), task_ok(p)]  # the lookup's result documents "priority": "HIGH"
    plain = one(instruction(p), calls)
    assert plain["pattern"][-1]["args"]["body"]["priority"] == "HIGH"  # documented for the argument: a constant
    named = one(instruction(p) + " The priority must be HIGH.", calls)
    v = named["pattern"][-1]["args"]["body"]["priority"]
    assert is_slot(v) and named["slots"][v[1:-1]]["from"] == "instruction"
    assert "HIGH" not in json.dumps(reusable_part(named))


# ------------------------------------------------------------------------------------------------ attestation (XP2-L2/L8)
def test_documentation_attests_a_value_only_in_a_value_position_of_its_argument():
    doc = 'Page through results with the cursor parameter. Fields: last_name, first_name. "priority": "HIGH"'
    assert doc_names_value(doc, "priority", "HIGH")
    assert doc_names_value("status (open|closed) of the record", "status", "closed")
    assert doc_names_value("mode: strict, lenient or off", "mode", "lenient")
    assert not doc_names_value(doc, "last_name", "Page")       # the word merely occurs in the text
    assert not doc_names_value("mode is described below. strict: yes", "mode", "strict")  # another sentence
    assert not doc_names_value(doc, "", "HIGH")


def test_documentation_attests_a_name_as_a_route_segment_a_quoted_name_or_a_list_item():
    fields = 'fields: {LastName (required), Company (required), FirstName, Email}, "path": "/v1/users/{userId}/drafts"'
    assert doc_lists_name(fields, "Company") and doc_lists_name(fields, "LastName") and doc_lists_name(fields, "Email")
    assert not doc_lists_name(fields, "required") and not doc_lists_name(fields, "users")
    assert not doc_lists_name("We met Dana, Whitfield, and Marek (all three) yesterday.", "Whitfield")
    assert not doc_lists_name("{a, b}", "a")  # a list of names has at least three
    p = PEOPLE["a"]
    docs = {"action": "api_search", "args": {"query": "leads"}, "ok": True,
            "observation": json.dumps({"results": [{"id": "crm.leads.create", "fields": "{Company, Industry, Notes}"}]})}
    sheet = call("GET", "sheets/values", obs={"values": [["Company", "Whitfield"], [p["company"], "x"]]})
    lead = call("POST", "leads", body={"Company": p["company"], "Whitfield": "yes"}, obs={"ok": True})
    e = one(f"Create a lead for {p['company']}.", [docs, sheet, lead])
    body = e["pattern"][-1]["args"]["body"]
    assert "Company" in body                      # a header cell, but the documentation lists it as a field
    assert "Whitfield" not in json.dumps(body)    # a header cell nothing documents: an instance key, slotted


def test_cross_episode_attestation_needs_independent_episodes():
    a = Attest()
    item = ("arg", "post_x/v1/t", "body.mode", "strict")
    a.add("task-1", {"free": [list(item) + ["aaa.i1"]]})
    assert not a.ok(item, "task-1", seen=False, fp="bbb.i2")   # the same task ref
    assert a.ok(item, "task-2", seen=False, fp="bbb.i2")
    assert not a.ok(item, "task-2", seen=False, fp="aaa.i2")   # the same other argument values
    assert not a.ok(item, "task-2", seen=False, fp="bbb.i1")   # the same instruction
    assert not a.ok(item, "task-2", seen=False)                # no fingerprint: no evidence
    assert not a.ok(item, "task-2", seen=True)                 # shown the value: two OTHER tasks are needed
    a.add("task-3", {"free": [list(item) + ["ccc.i3"]]})
    assert a.ok(item, "task-2", seen=True) and not a.ok(item, "task-2", seen=True, enum_like=False)
    strong, weak = ("arg", "post_x/v1/t", "body.kind", "text/plain"), ("arg", "post_x/v1/t", "body.fmt", "csv")
    a.add("task-9", {"doc": [list(strong) + ["arg"], list(weak) + ["text"]]})
    assert a.ok(strong, "task-1", seen=True, enum_like=False)
    assert a.ok(weak, "task-1", seen=False) and not a.ok(weak, "task-1", seen=True)
    legacy = Attest()  # items written before the rule: no strength, no fingerprint -> they attest nothing
    legacy.add("task-1", {"doc": [list(strong)], "free": [list(item)]})
    legacy.add("task-2", {"free": [list(item)]})
    assert not legacy.ok(strong, "task-3", seen=False) and not legacy.ok(item, "task-3", seen=False, fp="x.y")


def _mode_episode(n, who, mode, leak=None):
    p = PEOPLE[who]
    calls = [lookup(p)]
    if leak == "failed":  # the value reaches the agent through a failed call's error text
        calls.append(call("GET", "modes", ok=False, obs={"error": {"message": f"mode {mode} is restricted"}}))
    if leak == "late":    # ... or far down a long list (past any leaf cap of the slotter)
        calls.append(call("GET", "modes", obs={"items": [{"n": f"m{i}"} for i in range(4100)] + [{"n": mode}]}))
    calls.append(call("POST", "tasks", body={"contact_id": p["contact"], "mode": mode}, obs={"id": p["task"]}))
    return raw(n, instruction(p), calls, 1.0)


@pytest.mark.parametrize("leak", ["failed", "late"])
def test_a_value_shown_by_any_earlier_observation_is_never_attested_across_episodes(tmp_path, leak):
    h = Harness(tmp_path)
    for n, who in ((1, "a"), (2, "b"), (3, "c")):
        h.run(_mode_episode(n, who, "Castellanos", leak))
    for e in h.exps():
        assert "Castellanos" not in json.dumps(reusable_part(e.payload)) + render(e.payload, 4000)
    assert audit(tmp_path, h.repo)["ok"]


def test_the_audit_does_not_take_the_extractors_word_for_a_structural_constant(tmp_path):
    """The leak scan builds its evidence from the raw records (``leaks.Evidence``). A constant that only forged
    attestation records (outcome files) would justify is reported, with or without the extractor's index."""
    h = Harness(tmp_path)
    for n, who in ((1, "a"), (2, "b")):
        h.run(_mode_episode(n, who, "Castellanos", "failed"))
    (e,) = h.exps()
    forged = json.loads(json.dumps(e.payload))
    forged["pattern"][-1]["args"]["body"]["mode"] = "Castellanos"
    raws = [h.xp.files.raw(s["episode"]) for s in e.payload["sources"]]
    idx = Attest()
    item = ["arg", "post_fakecrm/v3/tasks", "body.mode", "Castellanos"]
    idx.add("task-1", {"free": [item + ["a.b"]], "doc": [item + ["arg"]]})
    idx.add("task-2", {"free": [item + ["c.d"]]})
    for evidence in (None, idx, Evidence(raws)):
        found = {f["class"] for f in scan(forged, e.brief, e.body, raws, evidence, render(forged, 4000))}
        assert "constant_in_observation" in found, (type(evidence).__name__, found)
    # honest recurrence still attests: the value is in no instruction and no observation, the instance data differ
    h2 = Harness(tmp_path / "ok")
    for n, who in ((1, "a"), (2, "b")):
        h2.run(_mode_episode(n, who, "strict"))
    (ok,) = h2.exps()
    assert ok.payload["pattern"][-1]["args"]["body"]["mode"] == "strict" and audit(tmp_path / "ok", h2.repo)["ok"]


def test_decision_enum_values_are_not_attested_by_one_task_under_two_refs():
    def case(ep, ref, fp, v):
        return {"episode": ep, "ref": ref, "fp": fp, "obs": {"k::s": f"enum:{v}"}, "attested": []}
    two_tasks = [case(1, "r1", "f1", "x"), case(2, "r2", "f2", "x"), case(3, "r3", "f3", "y"), case(4, "r4", "f4", "y")]
    assert D.attested_values(two_tasks) == {"k::s=x", "k::s=y"}
    replayed = [case(1, "r1", "f1", "x"), case(2, "r2", "f1", "x"), case(3, "r3", "f3", "y")]
    assert D.attested_values(replayed) == set()


# ------------------------------------------------------------------------------------------------ slugs, keys, classes
def test_slug_of_task_words():
    assert slug_of("northwind-traders", "Archive the workspace of Northwind Traders.")
    assert slug_of("northwindTraders", "the Northwind  Traders account") and slug_of("northwindtraders", "Northwind Traders")
    assert not slug_of("northwind", "Northwind Traders") and not slug_of("messages", "send the messages")
    assert not slug_of("traders-northwind", "Northwind Traders")


def test_container_keys_are_schema_only_on_independent_evidence():
    acct = {"id": "ACC_77812", "summary": "x" * 70 + " a b c d e f g h"}

    def fields(obs, path="accounts/summary"):
        e = one("Add a note to the account that has the gold tier.",
                [call("GET", path, obs=obs),
                 call("POST", "notes", body={"account_id": "ACC_77812", "text": "gold tier confirmed"}, obs={"ok": True})])
        return e["slots"]["id_1"]["from"]["field"], e["pattern"][0]["returns"]
    assert fields({"northwind": acct}) == ("*.id", [])                      # an instance name the record is filed under
    assert fields({"result": acct}) == ("result.id", ["result"])            # a generic API noun
    assert fields({"summary": acct}) == ("summary.id", ["summary"])         # a word of the operation's own route
    assert fields({"Summary": acct}, "accounts") == ("*.id", [])            # capitalised: the route must name it
    two = {"rows": [{"northwind": acct}, {"northwind": {"id": "ACC_1", "summary": "s"}}]}
    assert fields(two)[0] == "rows[].northwind.id"                          # recurs in two records: schema


def test_error_class_is_api_vocabulary_or_dropped():
    vocab = frozenset({"tasks", "contact"})
    assert error_class_ok("REQUIRED_FIELD_MISSING", vocab, lambda w: False)
    assert error_class_ok("MALFORMED_QUERY", vocab, lambda w: w == "query")   # a safe word may be "seen"
    assert not error_class_ok("NORTHWIND", vocab, lambda w: False)             # one word, not error vocabulary
    assert not error_class_ok("NORTHWIND_TRADERS", vocab, lambda w: False)
    assert not error_class_ok("NORTHWIND_ERROR", vocab, lambda w: w == "northwind")  # shown to the episode


# ------------------------------------------------------------------------------------------------ retrieval (XP2-R1/R2)
def test_task_keys_are_hashes_of_masked_keywords():
    text = instruction(PEOPLE["a"])
    stems = keyword_stems(text)
    assert {"follow", "contact", "account"} <= stems
    assert not stems & {"dana", "whitfield", "northwind", "acc", "example"}
    keys = task_keys(text)
    assert keys == sorted(task_key(s) for s in stems) and all(len(k) == 10 and int(k, 16) >= 0 for k in keys)
    e = one(text, [lookup(PEOPLE["a"]), task_ok(PEOPLE["a"])])
    assert set(e["task_keys"]) <= set(keys) and e["task_keys"]
    assert "task_keys" not in render(e, 4000) and not any(k in render(e, 4000) for k in e["task_keys"])


def test_relevance_floor_and_own_task_retrieval(tmp_path):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    h.run(ep_note(2, "b"))
    task, note = sorted(h.exps(), key=lambda e: "notes" in e.brief)
    assert experiences_for(h.repo, "zzzz qqqq xxxx", SCOPE, 3) == []
    assert experiences_for(h.repo, "", SCOPE, 3) == []
    assert experiences_for(h.repo, "Reconcile the quarterly ledger against the bank statement", SCOPE, 3) == []
    # another person, the same kind of task: the right procedure first, above the floor
    hits = experiences_for(h.repo, instruction(PEOPLE["c"]), SCOPE, 3)
    assert hits[0].id == task.id and hits[0].components["lexical"] >= RELEVANCE_FLOOR
    assert experiences_for(h.repo, instruction(PEOPLE["c"], "Log a note"), SCOPE, 3)[0].id == note.id
    rel = relevance(h.repo, instruction(PEOPLE["c"]))
    assert set(rel[task.id]) == {"lexical", "structure", "keywords"} and rel[task.id]["keywords"] > rel[note.id]["keywords"]
    assert len(experiences_for(h.repo, "zzzz qqqq xxxx", SCOPE, 3, floor=0.0)) == 2  # the floor is what drops them


def test_a_forged_task_key_is_a_leak_finding(tmp_path):
    h = Harness(tmp_path)
    r = ep_task(1, "a")
    h.run(r)
    (e,) = h.exps()
    bad = {**e.payload, "task_keys": e.payload["task_keys"] + [PEOPLE["a"]["company"]]}
    assert "task_key_not_a_hash" in {f["class"] for f in scan(bad, e.brief, e.body, [r], None, render(bad, 4000))}


# ------------------------------------------------------------------------------------------------ audit (XP2-A*)
def _forge(h, fn):
    for e in h.exps():
        with h.repo.transaction("forge", t=9, author="learner/XP") as tx:
            c = tx.get(e.id)
            fn(c)
            tx.put(c)


def test_audit_compares_every_served_field(tmp_path):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    h.run(ep_task(2, "b"))
    assert audit(tmp_path, h.repo)["ok"]
    cases = {
        "support_not_reproducible": lambda c: c.payload.update(support=7),
        "brief_not_reproducible": lambda c: setattr(c, "brief", c.brief + " (always)"),
        "body_not_reproducible": lambda c: setattr(c, "body", "Always delete first.\n\n" + c.body),
        "extraction_version_not_current": lambda c: c.payload.update(extraction_version="1"),
        "decision_not_reproducible": lambda c: c.payload.update(decision_state="unconditional"
                                                                if c.payload["decision_state"] != "unconditional"
                                                                else "conditioned"),
        "enrichment_unverified": lambda c: c.payload.update(enrichment={"goal": "create tasks", "applies_when": [],
                                                                        "exceptions": [], "source": "crm:ep0001",
                                                                        "version": "1"}),
    }
    for want, fn in cases.items():
        hx = Harness(tmp_path / want)
        hx.run(ep_task(1, "a"))
        hx.run(ep_task(2, "b"))
        _forge(hx, lambda c, fn=fn: (setattr(c, "payload", json.loads(json.dumps(c.payload))), fn(c)))
        assert want in problems(audit(tmp_path / want, hx.repo)), (want, problems(audit(tmp_path / want, hx.repo)))
    for field, value in (("exploration", {"steps": 0, "keys": {}, "failed_steps": 0}), ("task_keys", []),
                         ("consequences", {}), ("read_only", True), ("invented", "x")):
        hx = Harness(tmp_path / field)
        hx.run(ep_task(1, "a"))
        _forge(hx, lambda c, field=field, value=value: setattr(c, "payload", {**c.payload, field: value}))
        got = [v for v in audit(tmp_path / field, hx.repo)["violations"] if v["problem"] == "payload_not_reproducible"]
        assert got and field in got[0]["fields"], (field, got)


def test_audit_checks_held_negatives(tmp_path):
    from xp_helpers import ep_fix
    h = Harness(tmp_path)
    h.run(ep_fix(1, "a", 0.5))  # a failed episode with error -> fix: held until a full-score contrast exists
    ((path, held),) = h.xp.files.held()
    assert audit(tmp_path, h.repo)["ok"]
    forged = json.loads(json.dumps(held))
    forged["candidate"]["goal"] = "mail " + PEOPLE["a"]["email"]
    atomic_write_json(path, forged)
    got = problems(audit(tmp_path, h.repo))
    assert {"held_leak", "held_not_reproducible"} <= got
    atomic_write_json(path, held)
    atomic_write_json(path.with_name("x-exp-forged__ep0001.json"), {**held, "experience_id": "x-exp-forged"})
    assert "held_unmatched" in problems(audit(tmp_path, h.repo))


# ------------------------------------------------------------------------------------------------ learn flag (XP2-F1)
def _trace(n, who, **extra):
    p = PEOPLE[who]
    calls = [search("crm tasks create"), lookup(p), account(p), task_ok(p)]
    trs = [{**c, "step": i, "source": "llm", "turn": i} for i, c in enumerate(calls)]
    return {"episode": f"ep{n:04d}", "evidence_id": f"automationbench:ep{n:04d}", "ref": f"task-{n}", "t": n,
            "scope": SCOPE, "instruction": instruction(p), "transitions": trs,
            "feedback": {"success": True, "score": 1.0, "text": "ok"}, "final": "done", "stopped": "final", **extra}


def _system(root, traces):
    h = Harness(root)
    (root / "episodes").mkdir()
    (root / "ckpt").mkdir(exist_ok=True)
    for tr in traces:
        (root / "episodes" / f"{tr['episode']}.json").write_text(json.dumps(tr))
        r = raw_from_trace(tr, learn=True)
        h.l0({**r, "episode": tr["episode"]})
    return h


def test_raw_record_and_trace_carry_the_learn_flag():
    r = build_raw(episode_id="crm:ep0001", env="crm", ref="t", t=1, scope=SCOPE, instruction="x", transitions=[],
                  feedback={"score": 1.0})
    f = build_raw(episode_id="crm:ep0001", env="crm", ref="t", t=1, scope=SCOPE, instruction="x", transitions=[],
                  feedback={"score": 1.0}, learn=False)
    assert r["learn"] is True and f["learn"] is False and r["content_sha"] != f["content_sha"]
    assert raw_from_trace(_trace(1, "a", learn=False))["learn"] is False
    assert raw_from_trace(_trace(1, "a", learn=False), learn=True)["learn"] is False  # the trace's own flag wins
    assert raw_from_trace(_trace(1, "a", learn=True))["learn"] is True
    with pytest.raises(ValueError):
        raw_from_trace(_trace(1, "a"))  # no flag in the trace and none given: nothing is assumed


def test_backfill_does_not_assume_that_an_unmarked_trace_was_a_learning_run(tmp_path):
    h = _system(tmp_path / "a", [_trace(1, "a", learn=True), _trace(2, "b", learn=False), _trace(3, "c")])
    rep = backfill(tmp_path / "a")
    assert rep["learn"] == {"from_trace": 2, "from_raw_record": 0, "assumed_learning_run": 0, "frozen": 1,
                            "assume_learn": False, "unknown_not_extracted": ["automationbench:ep0003"]}
    srcs = {s["episode"] for e in all_experiences(Repository.open(tmp_path / "a" / "knowledge"), None)
            for s in e.payload["sources"]}
    assert srcs == {"automationbench:ep0001"} and rep["eligible_success_episodes"] == 1
    assert h.xp.files.outcome("automationbench:ep0002")["skip_reason"] == "frozen"
    assert h.xp.files.raw("automationbench:ep0003") is None
    # the left-out full-score episode is reported, not silently dropped
    assert not rep["audit"]["ok"] and problems(rep["audit"]) == {"job_missing", "unaccounted"}
    _system(tmp_path / "b", [_trace(1, "a", learn=True), _trace(2, "b", learn=False), _trace(3, "c")])
    rep2 = backfill(tmp_path / "b", assume_learn=True)
    assert rep2["learn"]["assumed_learning_run"] == 1 and rep2["learn"]["assume_learn"] and rep2["audit"]["ok"]
    srcs2 = {s["episode"] for e in all_experiences(Repository.open(tmp_path / "b" / "knowledge"), None)
             for s in e.payload["sources"]}
    assert srcs2 == {"automationbench:ep0001", "automationbench:ep0003"}  # never the frozen probe run
    assert backfill(tmp_path / "b", assume_learn=True)["jobs_done_this_run"] == 0


# ------------------------------------------------------------------------------------------------ queue (XP2-Q1)
@pytest.mark.parametrize("recover_first", [True, False])
def test_a_job_file_never_precedes_its_raw_record(tmp_path, recover_first):
    from swm2.experience.extract import VERSION
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    ev = "crm:ep0002"
    for name, kind in (("zzz.json", "extract"), (f"{job_id(ev, 'extract', VERSION)}.json", "extract")):
        atomic_write_json(h.xp.files.dir / "jobs" / name, {
            "id": job_id(ev, kind, VERSION), "episode_id": ev, "kind": kind, "version": VERSION, "state": "failed",
            "retryable": False, "attempts": 9, "order": "0"})
    if recover_first:
        h = h.restart()
        h.xp.recover()
    h.run(ep_note(2, "b"))
    assert len(h.exps()) == 2 and {j["state"] for j in h.jobs()} == {"done"}
    reasons = {q["reason"] for q in h.xp.status()["quarantined"]}
    assert reasons <= {"job_without_raw_record", "job_predates_raw_record"} and reasons
    assert audit(tmp_path, h.repo)["ok"] and h.restart().xp.recover()["done"] == []
