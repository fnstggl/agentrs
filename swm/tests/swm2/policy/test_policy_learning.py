"""SWM3 policy learning (swm2.policy): each test fails when its mechanism is disabled (fake models, no network)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import synth
from swm2.policy import PolicyStore, api, induce_kind
from swm2.policy.induce import advise
from swm2.policy.llm import propose

THRESH = lambda c, a, t: "escalate(reason=big)" if c["amount"] > 700 else "approve"          # docs say 500
ENUM = lambda c, a, t: "deny(reason=tier)" if a["tier"] == "bronze" else THRESH(c, a, t)   # nowhere in the docs


def band_gen(rng, i):
    """Every third request falls in the band where the written threshold (500) and the hidden one (700) differ."""
    case, acct = synth.default_gen(rng, i)
    if i % 3 == 0:
        case["amount"] = round(rng.uniform(520, 690), 2)
    return case, acct


def table(swm):
    return next(iter(swm.policy.tables()["desk/ops"].values()))


def test_hidden_threshold_is_induced_from_scores(tmp_path):
    dev, ex = synth.DeskDev(THRESH, gen=band_gen), synth.FollowingExecutor()
    swm = synth.system(tmp_path / "on", dev, ex)
    scores = synth.run_stream(swm, dev, 40)
    t = table(swm)
    rule = next(g for g in t["rules"] if g["decision"] == "escalate(reason=big)")
    p = rule["when"][0]
    assert p["f"] == "get_case.amount" and p["op"] == "gt" and 500 < p["lo"] <= 700 <= p["hi"]
    assert rule["support"]["full"] >= 5 and rule["evidence"]
    assert sum(scores[20:]) == 20                      # learned within the first 20 requests
    dev0, ex0 = synth.DeskDev(THRESH, gen=band_gen), synth.FollowingExecutor()
    off = synth.system(tmp_path / "off", dev0, ex0, policy=False)
    scores0 = synth.run_stream(off, dev0, 40)
    assert sum(scores0[20:]) < 20 and not (tmp_path / "off" / "policy").exists()   # same stream, flag off


def test_hidden_enum_rule_with_argument_value_is_found_by_exploration(tmp_path):
    dev, ex = synth.DeskDev(ENUM), synth.FollowingExecutor()
    swm = synth.system(tmp_path / "on", dev, ex)
    scores = synth.run_stream(swm, dev, 60)
    t = table(swm)
    rule = next(g for g in t["rules"] if g["decision"] == "deny(reason=tier)")
    assert [(p["f"], p["op"], p["v"]) for p in rule["when"]] == [("get_account.tier", "eq", "bronze")]
    assert sum(scores[45:]) == 15
    log = [json.loads(x) for x in (tmp_path / "on" / "policy" / "explore.jsonl").read_text().splitlines()]
    assert log and all({"episode", "decision", "novel", "score", "failed_before"} <= set(r) for r in log)
    assert any(r["novel"] and r["score"] == 1.0 for r in log)       # the trial that found it is logged
    assert len([r for r in log if r["novel"]]) <= 2 * swm.policy.opts["max_explore"]   # bounded
    # exploration disabled: the right decision is never tried, so it is never learned
    dev2, ex2 = synth.DeskDev(ENUM), synth.FollowingExecutor(stubborn=True)
    swm2 = synth.system(tmp_path / "noexp", dev2, ex2, opts={"explore": False})
    scores2 = synth.run_stream(swm2, dev2, 60)
    assert sum(scores2[40:]) < 20


def _rows(spec):
    return [{"episode": f"e{i}", "t": i, "feats": f, "decision": d, "score": float(full), "full": full}
            for i, (f, d, full) in enumerate(spec)]


def test_contrast_from_lower_score_rows_is_what_separates():
    full = [({"c.cat": "x", "c.amount": a}, "approve", True) for a in (100, 300, 450)] + \
           [({"c.cat": "x", "c.amount": a}, "escalate", True) for a in (900, 950, 990)]
    low = [({"c.cat": "x", "c.amount": a}, "escalate", False) for a in (520, 610, 700)]
    with_low = induce_kind(_rows(full + low), kind="k", named=[500.0])
    without = induce_kind(_rows(full), kind="k", named=[500.0])
    probe = {"c.cat": "x", "c.amount": 650}
    assert advise(without, probe)["decision"] == "escalate"          # full-score rows alone: the written 500
    a = advise(with_low, probe)
    assert a["decision"] == "approve" and with_low["avoid"] and with_low["avoid"][0]["n"] == 3
    thr = next(p for g in with_low["rules"] for p in g["when"] if p["op"] == "gt")
    assert 700 <= thr["lo"] and thr["hi"] == 900 and not thr["named"]   # bracketed by evidence, not the document


def test_two_feature_condition_and_identifier_roster():
    rows = [({"a.tier": t, "m.cat": c, "c.payee": f"P-{i % 7}"}, "approve", not (t == "basic" and c == "gift"))
            for i, (t, c) in enumerate([("basic", "gift"), ("gold", "gift"), ("basic", "food"), ("gold", "food")] * 4)]
    t = induce_kind(_rows(rows), kind="k")
    assert sorted(p["f"] for p in t["avoid"][0]["when"]) == ["a.tier", "m.cat"] and t["avoid"][0]["n"] == 4
    assert advise(t, {"a.tier": "basic", "m.cat": "gift"})["state"] == "unsettled"
    half = advise(t, {"a.tier": "basic"})                            # the other lookup has not happened yet
    assert half["state"] == "advice" and [p["f"] for u in half["unless"] for p in u["when"]] == ["a.tier", "m.cat"] \
        or sorted(p["f"] for u in half["unless"] for p in u["when"]) == ["a.tier", "m.cat"]
    roster = [({"c.payee": f"P-{i % 9}", "c.amount": 100 + i}, "approve", i % 9 not in (2, 5)) for i in range(36)]
    t2 = induce_kind(_rows(roster), kind="k")
    assert {p["v"] for a in t2["avoid"] for p in a["when"]} == {"P-2", "P-5"}
    assert all(p["f"] == "c.payee" for a in t2["avoid"] for p in a["when"])


def test_policy_change_opens_a_new_version_and_the_old_rule_is_no_longer_served(tmp_path):
    # until request 40: bronze -> deny(tier); afterwards bronze requests are approved like the others
    truth = lambda c, a, t: ("deny(reason=tier)" if (a["tier"] == "bronze" and t <= 40) else
                             ("escalate(reason=big)" if c["amount"] > 500 else "approve"))
    dev, ex = synth.DeskDev(truth), synth.FollowingExecutor()
    swm = synth.system(tmp_path, dev, ex)
    synth.run_stream(swm, dev, 40)
    old = next(g for g in table(swm)["rules"] if g["decision"] == "deny(reason=tier)")
    assert old["version"] == 1 and old["support"]["full"] >= 3
    scores = synth.run_stream(swm, dev, 50, start=40)
    st = swm.policy.state
    assert st["cuts"] and st["cuts"][0]["rule"] == old["id"] and st["versions"][old["id"]] == 2
    h = st["history"][0]
    assert h["rule"] == old["id"] and h["version"] == 1 and h["reason"] == "policy_change" and h["contradicted_by"]
    assert not any(g["id"] == old["id"] for g in table(swm)["rules"])        # the old version is gone from the table
    assert not any("-> deny(reason=tier) [" in s for s in ex.seen[-10:])     # ... and from the executor's context
    assert sum(scores[-20:]) == 20                                           # the new behaviour was learned
    # nothing averaged: the stale rows are still on disk, labelled by the cut, and not in the induction
    kinds = swm.policy.kind_rows("desk/ops")
    used = {r["episode"] for rows in kinds.values() for r in rows}
    stale = [r for r in swm.policy.rows if r["episode"] not in used]
    assert stale and all(r["t"] < st["cuts"][0]["t0"] for r in stale)


def test_rule_reaches_the_executor_before_its_decision_and_not_with_the_flag_off(tmp_path):
    dev, ex = synth.DeskDev(ENUM), synth.FollowingExecutor()
    swm = synth.system(tmp_path / "on", dev, ex)
    synth.run_stream(swm, dev, 60)
    ctx = next(s for s in reversed(ex.seen) if "tier\": \"bronze" in s)      # context AT the decision turn
    assert "Learned decision policy" in ctx and "get_account.tier = bronze -> deny(reason=tier)" in ctx
    assert "Learned policy for THIS request (matches: get_account.tier = bronze) -> deny(reason=tier)" in ctx
    tr = json.loads(sorted((tmp_path / "on" / "episodes").glob("*.json"))[-1].read_text())["policy"]
    assert tr["tokens"] <= swm.policy.opts["table_tokens"] + 2 * swm.policy.opts["advice_tokens"]
    # learning on, serving off: the table exists but nothing is put in front of the executor
    dev2, ex2 = synth.DeskDev(ENUM), synth.FollowingExecutor()
    swm2 = synth.system(tmp_path / "noserve", dev2, ex2, opts={"serve": False})
    synth.run_stream(swm2, dev2, 30)
    assert swm2.policy.rows and not any("Learned" in s for s in ex2.seen)
    dev3, ex3 = synth.DeskDev(ENUM), synth.FollowingExecutor()
    swm3 = synth.system(tmp_path / "off", dev3, ex3, policy=False)
    synth.run_stream(swm3, dev3, 30)
    assert not any("Learned" in s for s in ex3.seen)


def test_exploration_only_while_serving_never_on_a_frozen_test(tmp_path):
    dev, ex = synth.DeskDev(ENUM, gen=lambda rng, i: _bronze_every(rng, i, 3)), synth.FollowingExecutor(stubborn=True)
    swm = synth.system(tmp_path, dev, ex, opts={"max_explore": 0})           # never offered: stays unsettled
    synth.run_stream(swm, dev, 30)
    n_rows = len(swm.policy.rows)
    assert any(a.get("then") is None for a in table(swm)["avoid"])
    ex.seen.clear()
    synth.run_stream(swm, dev, 6, start=30, learn=False)                     # frozen test tasks
    unsettled = [s for s in ex.seen if "NOT settled" in s]
    assert unsettled and not any("chance to find out" in s or "trial that settles" in s for s in unsettled)
    assert len(swm.policy.rows) == n_rows                                    # and nothing is learned from them
    swm.policy.opts["max_explore"] = 5
    ex.stubborn = False
    ex.seen.clear()
    synth.run_stream(swm, dev, 3, start=36, learn=True)
    assert any("chance to find out" in s or "trial that settles" in s for s in ex.seen)


def _bronze_every(rng, i, k):
    case, acct = synth.default_gen(rng, i)
    acct["tier"] = "bronze" if i % k == 0 else acct["tier"] if acct["tier"] != "bronze" else "gold"
    return case, acct


class FixedLLM:
    def __init__(self, reply):
        self.reply, self.calls, self.material = reply, 0, ""

    def chat(self, messages, **kw):
        from swm.llm import ChatResult, Usage
        self.calls += 1
        self.material = messages[-1]["content"]
        return ChatResult(json.dumps(self.reply), "", Usage(prompt_tokens=10, completion_tokens=10, calls=1), {}, [])


def test_llm_proposals_are_accepted_only_if_they_fit_the_rows(tmp_path):
    dev, ex = synth.DeskDev(ENUM, gen=lambda rng, i: _bronze_every(rng, i, 3)), synth.FollowingExecutor(stubborn=True)
    swm = synth.system(tmp_path, dev, ex, opts={"max_explore": 0})
    synth.run_stream(swm, dev, 30)
    kind = next(iter(swm.policy.tables()["desk/ops"]))
    w = [{"feature": "get_account.tier", "op": "eq", "value": "bronze"}]
    llm = FixedLLM({"proposals": [
        {"kind": kind, "when": w, "decision": "deny(reason=tier)", "why": "tier rule"},          # fits
        {"kind": kind, "when": w, "decision": "approve", "why": "wrong: approve scored 0 there"},  # contradicted
        {"kind": kind, "when": [{"feature": "get_account.tier", "op": "eq", "value": "gold"}],
         "decision": "deny(reason=tier)", "why": "wrong: gold was approved with full score"},
        {"kind": kind, "when": [{"feature": "get_account.shoe_size", "op": "eq", "value": 9}],
         "decision": "deny(reason=tier)", "why": "unknown field"}]})
    rec = propose(swm.policy, "desk/ops", llm, t=31)
    assert llm.calls == 1 and rec["proposed"] == 4 and rec["accepted"] == 1 and len(rec["rejected"]) == 3
    assert "score 0" in llm.material and "get_account.tier" in llm.material   # it was given the table and rows
    ex.explore, ex.stubborn = False, False
    ex.seen.clear()
    scores = synth.run_stream(swm, dev, 9, start=30)
    assert any("Best current hypothesis: deny(reason=tier)" in s for s in ex.seen)
    assert not any("Best current hypothesis: approve" in s for s in ex.seen)
    assert sum(scores[-6:]) == 6                    # the accepted hypothesis was tried, scored, and became a rule
    assert any(g["decision"] == "deny(reason=tier)" for g in table(swm)["rules"])
    assert [p["status"] for p in swm.policy.state["proposals"] if p["decision"] == "deny(reason=tier)"
            and p["when"][0]["v"] == "bronze"] == ["confirmed"]


def test_llm_call_is_single_structured_and_scheduled(tmp_path):
    dev, ex = synth.DeskDev(ENUM, gen=lambda rng, i: _bronze_every(rng, i, 3)), synth.FollowingExecutor(stubborn=True)
    llm = FixedLLM({"proposals": [], "names": {}})
    swm = synth.system(tmp_path, dev, ex, opts={"max_explore": 0, "llm_every": 12}, learner=llm)
    synth.run_stream(swm, dev, 36)
    assert 3 <= llm.calls <= 3 + 36 // 3             # per block of 12, plus bounded on-demand calls; no session
    assert swm.usage.as_dict()["learner_policy"]["calls"] == llm.calls
    assert len((tmp_path / "policy" / "llm_calls.jsonl").read_text().splitlines()) == llm.calls


def test_handoff_api_gives_machine_evaluable_rules(tmp_path):
    dev, ex = synth.DeskDev(ENUM), synth.FollowingExecutor()
    swm = synth.system(tmp_path, dev, ex)
    synth.run_stream(swm, dev, 60)
    rules = api.settled_rules(tmp_path, "desk/ops")
    r = next(x for x in rules if x["action"]["text"] == "deny(reason=tier)")
    assert r["id"].startswith("pr-") and r["version"] == 1 and r["status"] == "settled" and r["role"] == "rule"
    assert r["when"] == [{"lookup": "get_account", "field": "tier", "op": "eq", "value": "bronze"}]
    assert r["action"]["calls"] == [{"op": "deny", "args": {"reason": "tier"}}] and r["lookups"] == ["get_account"]
    assert r["support"]["full"] >= 2 and r["evidence"]
    case = {"case_id": "C-1", "kind": "payment", "amount": 120.0}
    assert api.evaluate(r, {"get_case": case, "get_account": {"tier": "bronze"}}) is True
    assert api.evaluate(r, {"get_case": case, "get_account": {"tier": "gold"}}) is False
    assert api.evaluate(r, {"get_case": case}) is None
    d = api.decide(tmp_path, "desk/ops", {"get_case": case, "get_account": {"tier": "bronze"}})
    assert d["state"] == "advice" and d["decision"] == "deny(reason=tier)"
    assert any(x["role"] == "default" for x in rules)


def test_store_survives_restart_and_drops_rows_of_a_killed_task(tmp_path):
    dev, ex = synth.DeskDev(ENUM), synth.FollowingExecutor()
    swm = synth.system(tmp_path, dev, ex)
    synth.run_stream(swm, dev, 20)
    swm.save()
    synth.run_stream(swm, dev, 3, start=20)          # not checkpointed: "killed"
    swm.close()
    swm2 = synth.system(tmp_path, dev, synth.FollowingExecutor())
    assert swm2.resumed and len(swm2.policy.rows) == 20


# ------------------------------------------------------------------------------------------------ hygiene
REFUSED = Path(__file__).resolve().parents[3] / "results/swm3/dev2/diagnosis/q9_refused_outcome_writes_r2sys.json"


def test_recorded_refused_outcome_writes_are_now_accepted():
    """Replays the 26 writes the old [outcome] rule refused in the D2 learning run. The recording is a result
    artifact (results/swm3/dev*/ is git-ignored: learner text derived from AutomationBench development tasks), so
    on a checkout without it this test is SKIPPED with that reason -- never silently passed."""
    from swm2.knowledge import Entry, Scope
    from swm2.knowledge.hygiene import outcome_claim
    if not REFUSED.exists():
        pytest.skip(f"recorded refusals not present (git-ignored result artifact): {REFUSED.relative_to(REFUSED.parents[4])}")
    refused = json.loads(REFUSED.read_text())
    still = [x["brief"] for x in refused if outcome_claim(Entry(
        id="f-x", kind=x["kind"] or "fact", status="hypothesis", scope=Scope(paths=["a"]), brief=x["brief"]))]
    print(f"\nreplayed refused [outcome] writes: {len(refused)}; now accepted: {len(refused) - len(still)}")
    assert len(refused) == 26 and not still


def test_outcome_rule_no_longer_refuses_domain_nouns_but_still_refuses_unsupported_grading_claims():
    from swm2.knowledge.hygiene import grading_claims, negative_outcome_claim
    for claim in ("Escalating with over_limit earns full score above the limit", "deny scores 100 for roster payees",
                  "The grader checks only the final stage", "This is graded on the note text",
                  "Approving a gift-card purchase scored 0"):
        assert grading_claims(claim), claim
    for noun in ("the lead score is 5 on the Scoring Rules tab", "credit limit is 2000", "enterprise-grade plan",
                 "the playbook worksheet lists the rubric", "a credit note was posted"):
        assert not grading_claims(noun), noun
    assert negative_outcome_claim("Approving a gift-card purchase on a basic account scored 0")
    assert not negative_outcome_claim("deny_case scores 100 for roster payees")


def test_outcome_gate_contrast_and_negative_lessons(tmp_path):
    from swm2.knowledge import Entry, Repository, Scope
    from swm2.knowledge.hygiene import EpisodeIndex, outcome_gate_for, policy_of
    repo = Repository.init(tmp_path / "k", config={"write_policy": "enforce"})
    with repo.transaction("eps", t=1, author="learner/L0") as tx:
        for i, sc in ((1, 1.0), (2, 0.0)):
            tx.add(Entry(id=f"e-ep{i}", kind="episode", status="confirmed", scope=Scope(paths=["a"]),
                         brief=f"Episode {i}", derived_from=[f"x:ep{i}"], payload_type="swm2.episode/1",
                         payload={"evidence_id": f"x:ep{i}", "feedback": {"score": sc, "success": sc >= 1}},
                         meta={"score": sc, "reward": sc, "t": i}))
    idx = EpisodeIndex(repo.view, policy_of(repo))
    mk = lambda brief: Entry(id="f-y", kind="fact", status="hypothesis", scope=Scope(paths=["a"]), brief=brief)
    pos, neg = mk("Denying with the tier reason scores 100 for bronze accounts"), mk("Approving a bronze account scored 0")
    low, full = idx.episodes(["x:ep2"]), idx.episodes(["x:ep1"])
    assert outcome_gate_for(pos, low, idx)[0] is False             # what scores, citing only a failed run: refused
    assert outcome_gate_for(pos, full, idx)[0] is True
    assert outcome_gate_for(pos, idx.episodes(["x:ep1", "x:ep2"]), idx)[0] is True    # contrast
    assert outcome_gate_for(neg, low, idx)[0] is True              # what does NOT score: the failed run is its evidence
