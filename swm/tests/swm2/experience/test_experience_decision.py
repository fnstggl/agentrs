"""Decision-aware experiences (extraction version 3): decision context, value classes, decision groups, condition
induction, contrast records from failures without errors, check-first rendering. Both trace formats."""
import json

import pytest
from dec_helpers import CITY, INSTANCE_VALUES, LOOKUP, WRITES, episode, lookup_obs
from xp_helpers import Harness

from swm2.experience import VERSION, experiences_for, extract, render
from swm2.experience import decision as D
from swm2.experience.audit import audit
from swm2.experience.extract import reusable_part
from swm2.experience.pipeline import ExperiencePipeline

FORMATS = ["ab", "slb"]


def by_write(h, fmt):
    out = {}
    for e in h.exps("positive"):
        w = next(k for k in WRITES[fmt] if WRITES[fmt][k] in [s["key"] for s in e.payload["pattern"]])
        out[w] = e
    return out


def served_text(e):
    return json.dumps(reusable_part(e.payload), sort_keys=True) + "\n" + render(e.payload, 2000) + "\n" + e.brief \
        + "\n" + e.body.split("\n\nSources:")[0]


def problems(rep):
    return [v for v in rep["violations"]]


# ------------------------------------------------------------------------------------------------ (a)
@pytest.mark.parametrize("fmt", FORMATS)
def test_two_writes_separated_by_an_enum_field_are_one_group_with_two_conditioned_branches(tmp_path, fmt):
    h = Harness(tmp_path)
    h.run(episode(fmt, 1, "approve", level="low", docs=True))
    h.run(episode(fmt, 2, "escalate", level="high", docs=True))
    ex = by_write(h, fmt)
    a, b = ex["approve"].payload, ex["escalate"].payload
    assert VERSION == "3" and a["extraction_version"] == "3"
    assert a["decision"]["group"] == b["decision"]["group"] != "" and a["signature"] != b["signature"]
    assert [r["key"] for r in a["decision"]["reads"]] == [LOOKUP[fmt]]          # the lookup is kept, in order
    assert LOOKUP[fmt] not in [s["key"] for s in a["pattern"]]                  # ... although no value flows from it
    assert a["decision_state"] == b["decision_state"] == "conditioned"
    assert not a["decision_ambiguous"] and not a["conditional_unknown"]
    (ca,), (cb,) = a["applies_when"], b["applies_when"]
    assert (ca["key"], ca["path"], ca["op"], ca["values"], ca["excludes"]) == \
        (LOOKUP[fmt], "level", "in", ["enum:low"], ["enum:high"])
    assert (cb["values"], cb["excludes"]) == (["enum:high"], ["enum:low"])
    assert ca["support"] == {"full": 1, "contrast": 1} and a["not_when"] == []
    assert {x["label"] for x in a["decision_evidence"]} == {"support", "alternative"}
    # one item for the group: both alternatives with their conditions, not two unconditional procedures
    hits = experiences_for(h.repo, "settle the request on a case", h.exps()[0].payload["scope"], 3)
    assert len(hits) == 1 and len(hits[0].experience["group_members"]) == 2
    text = render(hits[0], 600)
    tail = " -> finish" if fmt == "slb" else ""                                # SLB: the decision, then ``finish``
    assert f"if level = <enum:low> -> {WRITES[fmt]['approve']}{tail} (1/1 full score)" in text
    assert f"if level = <enum:high> -> {WRITES[fmt]['escalate']}{tail} (1/1 full score)" in text
    assert D.CHECK_LINE in text and "otherwise decide from" in text
    # a single branch is rendered with its condition
    assert any(ln.startswith("When level = <enum:low> (look up first: " + LOOKUP[fmt])
               for ln in render(a, 600).split("\n"))
    assert audit(tmp_path, h.repo)["ok"], problems(audit(tmp_path, h.repo))


# ------------------------------------------------------------------------------------------------ (b)
@pytest.mark.parametrize("fmt", FORMATS)
def test_a_failure_without_error_under_another_observed_value_teaches_not_when(tmp_path, fmt):
    h = Harness(tmp_path)
    h.run(episode(fmt, 1, "approve", flagged=False))
    out = h.run(episode(fmt, 2, "approve", 0.0, flagged=True))                 # wrong decision, no errored action
    (e,) = h.exps()
    p = e.payload
    assert p["decision_state"] == "conditioned" and p["support"] == 1
    (nw,) = p["not_when"]
    assert (nw["key"], nw["path"], nw["values"], nw["support"]) == (LOOKUP[fmt], "flagged", ["bool:true"],
                                                                    {"below_full": 1})
    (aw,) = p["applies_when"]
    assert (aw["path"], aw["values"], aw["excludes"]) == ("flagged", ["bool:false"], ["bool:true"])
    # the labelled contrast record: stored WITH the full-score episode it contrasts with (outcome gate)
    rows = {r["episode"]: r for r in p["decision_evidence"]}
    assert rows[f"{fmt}:ep0002"]["label"] == "contrast_same_write" and rows[f"{fmt}:ep0002"]["score"] == 0.0
    assert rows[f"{fmt}:ep0002"]["observed"] == {f"{LOOKUP[fmt]}::flagged": "bool:true"}
    assert f"{fmt}:ep0002" in e.evidence_for and f"{fmt}:ep0001" in e.evidence_for
    assert [s["episode"] for s in p["sources"]] == [f"{fmt}:ep0001"]            # ... never as a source
    oc = h.xp.files.outcome(f"{fmt}:ep0002")
    assert oc["skip_reason"] is None and [(r["outcome"], r["experience_id"]) for r in oc["results"]] == \
        [("contrast", e.id)]
    assert "Not when flagged = true" in render(p, 600)
    assert audit(tmp_path, h.repo)["ok"], problems(audit(tmp_path, h.repo))
    # evaluation against a running task: UNKNOWN before the lookup, then by what it shows
    t = D.TaskObs("settle case CASE-9")
    assert D.evaluate(p, t)[0] == D.UNKNOWN
    t.add(LOOKUP[fmt].replace("{id}", "CASE-9"), lookup_obs(9, flagged=True))
    assert D.evaluate(p, t)[0] == D.FALSE
    t2 = D.TaskObs("settle case CASE-8")
    t2.add(LOOKUP[fmt].replace("{id}", "CASE-8"), lookup_obs(8, flagged=False))
    assert D.evaluate(p, t2)[0] == D.TRUE
    t3 = D.TaskObs("settle case CASE-7")
    t3.add(LOOKUP[fmt].replace("{id}", "CASE-7"), json.dumps({"case_id": "CASE-7"}))    # the field is not there
    assert D.evaluate(p, t3)[0] == D.UNKNOWN


def test_a_failed_episode_without_a_matching_group_keeps_the_skip(tmp_path):
    h = Harness(tmp_path)
    h.run(episode("slb", 1, "approve", 0.0, flagged=True))
    assert h.exps() == [] and h.xp.files.outcome("slb:ep0001")["skip_reason"] == "failed_no_errors"
    assert audit(tmp_path, h.repo)["ok"]


def test_the_contrast_is_found_in_either_arrival_order_and_taken_back_with_its_experience(tmp_path):
    h = Harness(tmp_path)
    h.run(episode("slb", 2, "approve", 0.0, flagged=True))                      # the failure first
    h.run(episode("slb", 1, "approve", flagged=False))
    (e,) = h.exps()
    assert e.payload["not_when"] and h.xp.files.outcome("slb:ep0002")["skip_reason"] is None
    # the full-score episode is re-delivered as a failure: the experience goes, and so does the contrast record
    r = episode("slb", 1, "approve", 0.0, flagged=False)
    with h.repo.transaction("L0 again", t=1, author="learner/L0") as tx:
        tx.edit("e-ep0001", meta={"score": 0.0, "t": 1})
    h.xp.record(r)
    h.xp.drain()
    assert [x for x in h.exps() if x.status != "retired"] == []
    oc = h.xp.files.outcome("slb:ep0002")
    assert oc["skip_reason"] == "failed_no_errors" and oc["results"] == []


def test_one_write_pattern_with_two_lookup_sequences_shares_its_contrasts(tmp_path):
    """The source episodes of one experience made different lookups. A failure under either sequence is a contrast
    of the experience, and only a field of the lookup they ALL made can become its condition."""
    h = Harness(tmp_path)
    h.run(episode("slb", 1, "approve", flagged=False))
    h.run(episode("slb", 2, "approve", flagged=False, account=True))
    h.run(episode("slb", 3, "approve", 0.0, flagged=True, account=True))
    (e,) = h.exps()
    p = e.payload
    assert p["support"] == 2 and p["decision_state"] == "conditioned"
    assert [(c["key"], c["path"], c["values"]) for c in p["not_when"]] == [("get_case_details", "flagged", ["bool:true"])]
    assert {r["episode"]: r["label"] for r in p["decision_evidence"]} == {
        "slb:ep0001": "support", "slb:ep0002": "support", "slb:ep0003": "contrast_same_write"}
    assert h.xp.files.outcome("slb:ep0003")["skip_reason"] is None
    assert audit(tmp_path, h.repo)["ok"], problems(audit(tmp_path, h.repo))


def test_a_failed_run_of_the_same_write_with_one_more_lookup_is_still_its_contrast(tmp_path):
    h = Harness(tmp_path)
    h.run(episode("slb", 1, "approve", flagged=False))
    h.run(episode("slb", 2, "approve", 0.0, flagged=True, account=True))        # another shape, same write
    h.run(episode("slb", 3, "escalate", 0.0, flagged=True, account=True))       # another write: not a contrast
    (e,) = h.exps()
    assert e.payload["decision_state"] == "conditioned" and e.payload["not_when"][0]["path"] == "flagged"
    assert {r["episode"]: r["label"] for r in e.payload["decision_evidence"]} == {
        "slb:ep0001": "support", "slb:ep0002": "contrast_same_write"}
    assert h.xp.files.outcome("slb:ep0002")["skip_reason"] is None
    assert h.xp.files.outcome("slb:ep0003")["skip_reason"] == "failed_no_errors"
    assert D.same_write_contrasts("w", [{"full": True, "wsig": "w", "reads": [{"key": "a"}]}],
                                  [{"full": False, "wsig": "w", "reads": [{"key": k} for k in "abc"]}]) == []
    assert audit(tmp_path, h.repo)["ok"], problems(audit(tmp_path, h.repo))


# ------------------------------------------------------------------------------------------------ (c)
@pytest.mark.parametrize("fmt", FORMATS)
def test_a_single_episode_is_conditional_unknown_and_never_rendered_as_a_procedure(tmp_path, fmt):
    h = Harness(tmp_path)
    h.run(episode(fmt, 1, "approve"))
    (e,) = h.exps()
    p = e.payload
    assert p["decision_state"] == "conditional_unknown" and p["conditional_unknown"] is True
    assert p["applies_when"] == [] and p["not_when"] == []
    assert [r["label"] for r in p["decision_evidence"]] == ["support"]          # no contrast, no alternative
    text = render(p, 600)
    assert f"What to check before deciding ({D.CHECK_LINE}):" in text
    assert "worked once; the situation it fit was not recorded" in text
    assert "mechanics only, not a procedure to follow" in text and WRITES[fmt]["approve"] in text
    assert "\nSteps:" not in text and "When " not in text                       # no plan, no claimed condition
    assert not D.plan_allowed(p)
    # a second full-score run of the same write: now it worked twice and nothing contradicts it
    h.run(episode(fmt, 2, "approve"))
    (e,) = h.exps()
    assert e.payload["decision_state"] == "unconditional" and e.payload["support"] == 2
    assert "\nSteps:" in render(e.payload, 600) and D.plan_allowed(e.payload)


def test_an_experience_without_a_lookup_before_its_write_stays_a_procedure():
    r = episode("slb", 1, "approve")
    r["transitions"] = r["transitions"][1:]                                    # no lookup at all
    (p,) = extract(r)["experiences"]
    assert p["decision_state"] == "no_lookup" and p["decision"]["reads"] == [] and D.plan_allowed(p)


# ------------------------------------------------------------------------------------------------ (d)
@pytest.mark.parametrize("fmt", FORMATS)
def test_no_separating_field_is_decision_ambiguous(tmp_path, fmt):
    h = Harness(tmp_path)
    h.run(episode(fmt, 1, "approve"))
    h.run(episode(fmt, 2, "approve", 0.0))                                      # same observations, lower score
    h.run(episode(fmt, 3, "escalate"))                                          # ... and another write that worked
    ex = by_write(h, fmt)
    for w in ("approve", "escalate"):
        p = ex[w].payload
        assert p["decision_state"] == "ambiguous" and p["decision_ambiguous"] is True
        assert p["applies_when"] == [] and p["not_when"] == []
        alts = {tuple(a["writes"][:1]): (a["full"], a["below_full"]) for a in p["alternatives"]}
        assert alts == {(WRITES[fmt]["approve"],): (1, 1), (WRITES[fmt]["escalate"],): (1, 0)}
        text = render(p, 800)
        assert "no recorded field separates the outcomes" in text and "\nSteps:" not in text
        assert not D.plan_allowed(p)
    assert audit(tmp_path, h.repo)["ok"], problems(audit(tmp_path, h.repo))


# ------------------------------------------------------------------------------------------------ value classes
def test_value_classes_never_hold_free_text_names_identifiers_or_numbers():
    o = D.Obs(lookup_obs(1, level="high", flagged=True, amount=950.0), "settle case CASE-4101 for Ingrid Solberg")
    assert o.classes == {"level": {"enum:high"}, "flagged": {"bool:true"}, "city": {"enum:" + CITY}}
    assert {"case_id", "customer"} <= o.many and "note" not in o.classes        # identifier, name, text: no class
    assert o.nums == {"amount": 950.0} and o.texts == {"note": [7001.0]}
    lst = D.Obs(json.dumps({"items": [], "rows": [{"state": "open"}, {"state": "closed"}], "gone": None}))
    assert lst.classes == {"items[]#": {"list:empty"}, "rows[]#": {"list:nonempty"},
                           "rows[].state": {"enum:open", "enum:closed"}, "gone": {"null"}}
    many = D.Obs(json.dumps({"rows": [{"tag": t} for t in ("a_a", "b_b", "c_c", "d_d", "e_e")]}))
    assert "rows[].tag" not in many.classes                                     # not low-cardinality
    named = D.Obs(json.dumps({"level": "urgent"}), "handle the urgent request")
    assert named.classes == {}                                                  # named in the request: not recorded


def test_an_enum_value_needs_documentation_or_two_task_refs_and_a_field_that_varies(tmp_path):
    h = Harness(tmp_path)
    h.run(episode("slb", 1, "approve", level="low"))
    h.run(episode("slb", 2, "escalate", level="high"))
    # each value was seen by ONE task and no documentation names it: no enum class, so nothing separates
    assert {e.payload["decision_state"] for e in h.exps()} == {"ambiguous"}
    assert all("enum:" not in served_text(e) for e in h.exps())
    h.run(episode("slb", 3, "approve", level="low"))
    h.run(episode("slb", 4, "escalate", level="high"))
    ex = by_write(h, "slb")
    assert ex["approve"].payload["applies_when"][0]["values"] == ["enum:low"]   # two refs each, the field varies
    assert ex["approve"].payload["applies_when"][0]["support"] == {"full": 2, "contrast": 2}
    # the city is the same string in all four episodes: it cannot discriminate and is never recorded
    for e in h.exps():
        assert CITY not in served_text(e)
    assert audit(tmp_path, h.repo)["ok"], problems(audit(tmp_path, h.repo))


def test_a_numeric_field_is_compared_with_the_threshold_the_request_named(tmp_path):
    h = Harness(tmp_path)
    h.run(episode("slb", 1, "approve", limit=500, amount=120.0))
    h.run(episode("slb", 2, "escalate", limit=800, amount=2300.0))
    ex = by_write(h, "slb")
    (c,) = ex["approve"].payload["applies_when"]
    assert (c["path"], c["against"], c["values"], c["excludes"]) == ("amount", "task#1", ["cmp:lt"], ["cmp:gt"])
    assert "amount < <number 1 named in the task>" in render(ex["approve"].payload, 600)
    for e in h.exps():                                                          # neither the amounts nor the limits
        assert not any(x in served_text(e) for x in ("120", "2300", "500", "800"))
    t = D.TaskObs("Please settle case CASE-4190. Amounts above 300 need a second reviewer.")
    t.add("get_case_details", lookup_obs(90, amount=900.0))
    assert D.evaluate(ex["approve"].payload, t)[0] == D.FALSE and D.evaluate(ex["escalate"].payload, t)[0] == D.TRUE


# ------------------------------------------------------------------------------------------------ (g)
@pytest.mark.parametrize("fmt", FORMATS)
def test_no_instance_value_enters_a_reusable_field_and_the_gate_scans_conditions(tmp_path, fmt):
    h = Harness(tmp_path)
    for n, (w, lvl, fl, sc) in enumerate([("approve", "low", False, 1.0), ("escalate", "high", False, 1.0),
                                          ("approve", "low", True, 0.0), ("approve", "low", False, 1.0),
                                          ("escalate", "high", True, 1.0)], 1):
        h.run(episode(fmt, n, w, sc, level=lvl, flagged=fl, docs=True, limit=400 + n))
    assert {e.payload["decision_state"] for e in h.exps()} == {"conditioned"}
    for e in h.exps():
        text = served_text(e)
        assert not any(v in text for v in INSTANCE_VALUES), [v for v in INSTANCE_VALUES if v in text]
    rep = audit(tmp_path, h.repo)
    assert rep["ok"], problems(rep)
    # which write fits (level) and when the same write failed (flagged) are separate predicates
    ap = by_write(h, fmt)["approve"].payload
    assert [(c["path"], c["values"]) for c in ap["applies_when"]] == [("level", ["enum:low"])]
    assert [(c["path"], c["values"]) for c in ap["not_when"]] == [("flagged", ["bool:true"])]
    for level, flagged, want in (("low", False, D.TRUE), ("low", True, D.FALSE), ("high", False, D.FALSE)):
        t = D.TaskObs("settle the request")
        t.add(LOOKUP[fmt].replace("{id}", "CASE-1"), lookup_obs(1, level=level, flagged=flagged))
        assert D.evaluate(ap, t)[0] == want, (level, flagged)
    # a planted instance value in a condition is a leak finding of the INDEPENDENT scan (gate and audit)
    from swm2.experience import leaks
    e = by_write(h, fmt)["approve"]
    raws = [h.xp.files.raw(s["episode"]) for s in e.payload["sources"]]
    for value, cls in ((f"enum:{CITY}", "condition_value_not_attested"), ("enum:Ingrid", "condition_value_in_instruction"),
                       ("enum:CASE-4101", "condition_value_shape"), ("text:whatever", "condition_value_class")):
        bad = json.loads(json.dumps(e.payload))
        bad["applies_when"][0]["values"] = [value]
        found = {f["class"] for f in leaks.scan(bad, e.brief, e.body, raws[:1], h.xp.attest(), render(bad, 4000))}
        assert cls in found, (value, found)


def test_reextraction_is_idempotent_and_a_v2_store_is_brought_to_v3(tmp_path):
    h = Harness(tmp_path)
    for n, (w, fl, sc) in enumerate([("approve", False, 1.0), ("approve", True, 0.0), ("escalate", True, 1.0)], 1):
        h.run(episode("slb", n, w, sc, flagged=fl))
    snap = {e.id: json.dumps(e.payload, sort_keys=True) for e in h.exps()}
    head = h.repo.head
    assert h.xp.reextract() == {"stale_experiences": 0, "episodes": 0}
    assert h.xp.drain()["done"] == [] and h.xp.decision_pass()["updated"] == [] and h.repo.head == head
    h.xp.reextract(force=True)                                                  # everything again, from the records
    h.xp.drain()
    again = {e.id: json.dumps(e.payload, sort_keys=True) for e in h.exps() if e.status != "retired"}
    assert again == snap
    head = h.repo.head
    assert h.xp.drain()["done"] == [] and h.repo.head == head
    # a store of the previous extraction version: its experiences have no decision fields and are re-extracted
    with h.repo.transaction("as v2", author="learner/XP") as tx:
        for e in h.exps():
            x = tx.get(e.id)
            x.payload = {k: v for k, v in x.payload.items() if not k.startswith(("decision", "applies", "not_when",
                                                                                 "conditional", "alternatives"))}
            x.payload["extraction_version"] = "2"
            tx.put(x)
    for oc in h.xp.files.outcomes():
        oc["extraction_version"] = "2"
        oc.pop("decision", None)
        (tmp_path / "experience" / "outcomes" / f"{oc['episode_id'].split(':')[1]}.json").write_text(json.dumps(oc))
    assert all(D.state_of(e.payload) == "n/a" for e in h.exps())                # an old payload is served as before
    h2 = h.restart()
    assert h2.xp.reextract()["stale_experiences"] == 2
    h2.xp.drain()
    assert {e.id: json.dumps(e.payload, sort_keys=True) for e in h2.exps() if e.status != "retired"} == snap
    assert audit(tmp_path, h2.repo)["ok"], problems(audit(tmp_path, h2.repo))


def test_induction_is_a_pure_function_of_the_cases_in_any_order():
    def case(n, w, full, **obs):
        return {"episode": f"e{n}", "ref": f"t{n}", "t": n, "wsig": w, "writes": [w], "full": full, "score": float(full),
                "obs": {f"k::{k}": v for k, v in obs.items()}, "attested": []}
    cs = [case(1, "A", True, f="bool:false", s="enum:x"), case(2, "A", True, f="bool:false", s="enum:y"),
          case(3, "A", False, f="bool:true", s="enum:x"), case(4, "B", True, f="bool:true", s="enum:y"),
          case(5, "B", True, f="bool:true", s="enum:x")]
    a = D.induce(cs)["by_write"]
    assert a == D.induce(list(reversed(cs)))["by_write"]
    # enum attestation across episodes: two task refs per value, and a field that varies (2..6 values)
    assert D.attested_values(cs) == {"k::s=x", "k::s=y"}
    assert D.attested_values(cs[:2]) == set()                                   # one task ref per value
    assert D.attested_values([cs[0], cs[2], cs[1]]) == {"k::s=x"}               # y: seen by one task only
    assert D.attested_values([cs[0], cs[2]]) == set()                           # the field does not vary
    same_ref = [dict(cs[0], episode="e9"), cs[0], cs[1]]
    assert D.attested_values(same_ref) == set()                                 # twice by the SAME task ref
    wide = [case(n, "A", True, s=f"enum:{v}") for n, v in enumerate("abcdefg" * 2)]
    assert D.attested_values(wide) == set()                                     # 7 distinct values: not an enum
    assert a["A"]["decision_state"] == "conditioned"
    assert [(c["path"], c["values"], c["support"]) for c in a["A"]["applies_when"]] == \
        [("f", ["bool:false"], {"full": 2, "contrast": 2})]
    assert [(c["path"], c["values"]) for c in a["A"]["not_when"]] == [("f", ["bool:true"])]
    # B took its write under flagged=true with full score twice; A failed once under flagged=true
    assert a["B"]["decision_state"] == "conditioned" and a["B"]["not_when"] == []
    # nothing is claimed from absence: a contrast that did not show the field does not make it a condition
    c = D.induce([case(1, "A", True, f="bool:false"), case(2, "A", False)])["by_write"]
    assert c["A"]["decision_state"] == "ambiguous" and c["A"]["applies_when"] == []
    # one more full-score A under flagged=true: nothing separates A from B or from its own failure any more
    b = D.induce(cs + [case(6, "A", True, f="bool:true", s="enum:x")])["by_write"]
    assert b["A"]["decision_state"] == b["B"]["decision_state"] == "ambiguous"


def test_pipeline_extract_is_unchanged_for_frozen_and_read_only_episodes():
    r = episode("slb", 1, "approve")
    assert extract({**r, "learn": False})["decision"] is None
    ro = episode("ab", 2, "approve")
    ro["transitions"] = ro["transitions"][:1]                                   # the lookup only
    res = extract(ro)
    assert res["decision"] is None and res["experiences"][0]["decision_state"] == "n/a"
    assert ExperiencePipeline.decision_pass.__doc__
