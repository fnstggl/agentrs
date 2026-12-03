"""Tests of cam_live.feedback (directive 2026-12-03, generalized environmental feedback; docs/RF.md)."""
import json
import math
import random

import pytest
import torch

from cam_live.contracts import (ActionResult, ActionSpec, CandidateEvaluation, Decision, ExperienceRecord,
                                Observation, OutcomeObservation, OutcomeQuery, OutcomeStatus, Provenance, Quantity,
                                ResultStatus, Trust)
from cam_live.feedback.authority import AuthorityConfig, ConsequenceAuthority
from cam_live.feedback.hub import FeedbackHub, HubConfig
from cam_live.feedback.ledger import (ANCHOR, CHANGE, CORRECTION, LATE, OBSERVED, REMOVED, UNAVAILABLE,
                                      ConsequenceLedger, LedgerError, Origin, Reading)
from cam_live.feedback.metrics import (CUMULATIVE, EVENT, INCREMENT, MetricDescriptor, MetricRegistry,
                                       numeric_leaves, split_metric)
from cam_live.feedback.obligations import ACTIVE, DONE, EXPIRED, ObligationBook, ObligationConfig
from cam_live.feedback.value import ConsequenceValue, HashEmbedder, Sample, ValueConfig
from cam_live.reward.assemble import STORED_KEY


# ============================================================================================ metrics
def test_split_metric_separates_instances_from_the_shared_key():
    assert split_metric("discord.human_responses.123456789012.987654321098") == (
        "discord.human_responses.*.*", "123456789012.987654321098")
    assert split_metric("lab.adopters.from.act_3fa92c1d") == ("lab.adopters.from.*", "act_3fa92c1d")
    assert split_metric("feed.views.post_act_9a8b7c") == ("feed.views.*", "post_act_9a8b7c")
    assert split_metric("discord.invite_joins.AbCdEf", ids=["AbCdEf"]) == ("discord.invite_joins.*", "AbCdEf")
    assert split_metric("observed.exec.modality.visual_heavy.n") == ("observed.exec.modality.visual_heavy.n", "")


def test_numeric_leaves_skip_identifiers_times_names_and_list_items():
    data = {"score": 12, "num_comments": 3, "id": 99, "created_utc": 1796244963, "author": {"name": "x"},
            "replies": [{"user": "alice", "score": 5}, {"user": "bob", "score": 1}], "Alice123": 7,
            "stats": {"views": 40.5, "updated_at": 5}}
    got = dict(numeric_leaves(data, prefix="reddit"))
    assert got == {"reddit.score": 12.0, "reddit.num_comments": 3.0, "reddit.replies.n": 2.0,
                   "reddit.stats.views": 40.5}


def test_registry_discovers_quantities_and_declared_metrics_without_values():
    reg = MetricRegistry()
    obs = Observation(obs_id="o1", ts=1.0, kind="tool_result", quantities=[Quantity("site.page_views", 30.0)],
                      provenance=Provenance(source="publishing", trust=Trust.UNTRUSTED), data={"visitors": 7})
    found = dict((m.key, v) for m, v in reg.discover_observation(obs))
    assert found["site.page_views"] == 30.0 and found["publishing.visitors"] == 7.0
    q = OutcomeQuery(query_id="q1", metric="discord.human_responses.1.2", kind="count", description="people responded")
    m = reg.from_query(q, verified=True)
    assert m.verified and m.provenance == "verifier" and reg.get(q.metric) is not None
    before = reg.get("site.page_views").reliability
    reg.note_conflict("site.page_views")
    assert reg.get("site.page_views").reliability < before


# ============================================================================================ ledger
def _origin(exp="e1", ts=100.0):
    return Origin(decision_id="d1", exp_id=exp, action_id="a1", objective_id="obj", ts=ts)


def test_level_readings_become_changes_counted_once_whatever_their_order(tmp_path):
    reg = MetricRegistry()
    reg.register(MetricDescriptor(key="post.score", semantics=CUMULATIVE))
    led = ConsequenceLedger(reg, path=str(tmp_path / "c.jsonl"))
    led.register_artifact("p1", _origin(), baselines={"post.score": 0.0})
    evs = [led.admit(Reading("post.score", v, t, artifact="p1")) for v, t in
           ((3, 200), (3, 200), (5, 300), (4, 250), (2, 400))]
    assert evs[1] is None                                       # the same reading twice: nothing
    kinds = [e.kind for e in evs if e is not None]
    assert kinds == [ANCHOR, CHANGE, LATE, CHANGE]
    deltas = [e.delta for e in evs if e is not None]
    assert deltas == [3.0, 2.0, 0.0, -3.0]                      # a fall is kept, not clipped
    assert sum(deltas) == 2.0 - 0.0                             # last - baseline
    assert reg.get("post.score").reliability < 0.85             # a cumulative total fell: less reliable
    corr = led.admit(Reading("post.score", 6, 410, artifact="p1", corrects=True))
    assert corr.kind == CORRECTION and corr.delta == 4.0
    assert led.totals(led.for_exp("e1"))["post.score"][0] == 6.0
    assert all(e.horizon_s == e.observed_at - 100.0 for e in led.for_exp("e1"))
    # replay verifies the hash chain and restores the same state
    led2 = ConsequenceLedger(MetricRegistry(), path=str(tmp_path / "c.jsonl"))
    assert led2.head == led.head and led2.latest("p1", "post.score") == led.latest("p1", "post.score")
    assert led2.admit(Reading("post.score", 6, 410, artifact="p1", corrects=True)) is None


def test_unknown_baseline_unavailable_removed_and_increment_semantics(tmp_path):
    reg = MetricRegistry()
    reg.register(MetricDescriptor(key="replies.new", semantics=INCREMENT))
    led = ConsequenceLedger(reg)
    led.register_artifact("p1", _origin())
    a = led.admit(Reading("views", 40, 200, artifact="p1"))
    assert a.kind == ANCHOR and a.delta is None                 # the level before is unknown, not 0
    u = led.admit(Reading("views", None, 250, artifact="p1", status=UNAVAILABLE))
    assert u.kind == UNAVAILABLE and u.delta is None and u.value is None
    i1, i2 = led.admit(Reading("replies.new", 2, 260, artifact="p1")), led.admit(Reading("replies.new", 1, 270,
                                                                                         artifact="p1"))
    assert (i1.delta, i2.delta) == (2.0, 1.0)
    r1 = led.admit(Reading("views", 10, 300, artifact="p1", status=REMOVED))
    r2 = led.admit(Reading("likes", 1, 310, artifact="p1", status=REMOVED))
    assert r1.kind == REMOVED and r1.metric == "artifact.removed" and r2 is None     # removed once
    assert reg.get("artifact.removed").semantics == EVENT
    tot = led.totals(led.for_exp("e1"))
    assert "views" not in tot and tot["replies.new"] == (3.0, 2) and tot["artifact.removed"] == (1.0, 1)


def test_later_declared_metrics_of_the_same_artifact_keep_their_baselines():
    led = ConsequenceLedger(MetricRegistry())
    o = _origin()
    led.register_artifact("p1", o, baselines={"views": 0.0})
    led.register_artifact("p1", o, baselines={"clicks": 0.0})
    led.register_artifact("p1", _origin(exp="intruder"), baselines={"likes": 0.0})   # another origin: ignored
    assert led.admit(Reading("clicks", 4, 200, artifact="p1")).delta == 4.0
    assert led.admit(Reading("likes", 4, 200, artifact="p1")).delta is None
    with pytest.raises(LedgerError):
        led.admit(Reading("shares", 1, 210, artifact="p1", corrects=True))


def test_a_tampered_ledger_file_is_refused(tmp_path):
    p = tmp_path / "c.jsonl"
    led = ConsequenceLedger(MetricRegistry(), path=str(p))
    led.register_artifact("p1", _origin(), baselines={"v": 0.0})
    led.admit(Reading("v", 3, 200, artifact="p1"))
    led.admit(Reading("v", 5, 300, artifact="p1"))
    lines = p.read_text().splitlines()
    d = json.loads(lines[-1])
    d["delta"] = 50.0
    lines[-1] = json.dumps(d, sort_keys=True)
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(LedgerError):
        ConsequenceLedger(MetricRegistry(), path=str(p))


# ============================================================================================ obligations
def test_obligations_adapt_intervals_end_and_carry_across_runs(tmp_path):
    cfg = ObligationConfig(enabled=True, min_interval_s=100, max_interval_s=1600, horizon_s=10_000,
                           settle_after_s=0, max_unchanged=2)
    book = ObligationBook(cfg, path=str(tmp_path / "ob.json"))
    q = OutcomeQuery(query_id="q0", metric="feed.views.p1", kind="count", horizon_s=100, description="views")
    ob = book.open(q, artifact="p1", origin={"ts": 0.0, "exp_id": "e1", "objective_id": "o"}, now=0.0)
    assert ob is not None and book.open(q, artifact="p1", origin={"ts": 0.0}, now=0.0) is None
    assert book.due(150.0) == []
    qs = book.due(200.0)
    assert len(qs) == 1 and qs[0].metric == "feed.views.p1" and qs[0].horizon_s == 0.0
    assert book.due(10_000.0) == []                                  # one question outstanding at a time
    book.answered(qs[0].query_id, 5.0, 200.0)                         # first reading
    i0 = ob.interval_s
    q2 = book.due(ob.next_due)[0]
    book.answered(q2.query_id, 9.0, ob.next_due)                     # changed: interval shrinks
    assert ob.interval_s < i0 * 2 and ob.interval_s >= 100
    for _ in range(2):                                               # unchanged twice: done
        qn = book.due(ob.next_due)[0]
        book.answered(qn.query_id, 9.0, ob.next_due)
    assert ob.status == DONE
    q3 = OutcomeQuery(query_id="q3", metric="feed.likes.p1", kind="count", horizon_s=100)
    ob3 = book.open(q3, artifact="p1", origin={"ts": 0.0, "objective_id": "o"}, now=0.0)
    out = book.due(500.0)[0]
    assert ob3.outstanding == out.query_id
    book.answered(out.query_id, None, 500.0, status="unavailable")   # unavailable is counted, never 0
    assert ob3.last_value is None and ob3.unavailable == 1
    book.save()
    nb = ObligationBook(cfg, path=str(tmp_path / "ob.json")).carry(now=600.0)
    assert list(nb.items) == [ob3.oid] and nb.items[ob3.oid].outstanding == ""
    assert len(nb.pending_for(objective_id="o")) == 1
    assert nb.due(20_000.0) == [] and nb.items[ob3.oid].status == EXPIRED


# ============================================================================================ value
def _tuple(metric, delta, h=3600.0):
    return (metric, float(delta), h, 0.9, "platform_api", "cumulative")


def test_an_untrained_value_is_zero_and_learning_finds_the_predictive_metric():
    reg = MetricRegistry()
    for m in ("clicks", "views"):
        reg.register(MetricDescriptor(key=m, meaning=f"{m} of the post", semantics=CUMULATIVE))
    val = ConsequenceValue(reg, ValueConfig(enabled=True, refit_every=10_000, min_samples=1, steps_per_fit=300,
                                            n_placebo=3, seed=0))
    assert val.weights("grow members", ["clicks", "views"]) == {"clicks": 0.0, "views": 0.0}
    rng = random.Random(0)
    for i in range(200):
        bait = rng.random() < 0.4
        adopt = 0 if bait else rng.randint(0, 6)
        clicks = adopt + rng.randint(0, 2)
        views = (100 if bait else 20) + rng.randint(0, 10)
        val.add_sample(Sample("grow members", [_tuple("clicks", clicks), _tuple("views", views)], float(adopt)))
    val.fit()
    w = val.weights("grow members", ["clicks", "views"])
    assert w["clicks"] > 0.3 and w["views"] < w["clicks"] / 5        # per unit (no ledger scales here)
    est = val.value("grow members", [])
    assert est["mean"] == 0.0 and est["n_events"] == 0 and len(est["placebo"]) == 4 and est["label"] == "estimate"
    sd = val.state_dict()
    v2 = ConsequenceValue(reg, ValueConfig(enabled=True, n_placebo=3, seed=0))
    v2.load_state_dict(sd)
    assert v2.weights("grow members", ["clicks"])["clicks"] == pytest.approx(w["clicks"], rel=1e-6)
    assert v2.version == val.version


def test_goal_conditioning_gives_the_same_metric_different_values():
    reg = MetricRegistry()
    for m in ("clicks", "views"):
        reg.register(MetricDescriptor(key=m, meaning=f"{m} of the post", semantics=CUMULATIVE))
    val = ConsequenceValue(reg, ValueConfig(enabled=True, refit_every=10_000, min_samples=1, steps_per_fit=400,
                                            n_placebo=0, seed=1))
    rng = random.Random(1)
    for i in range(300):
        clicks, views = rng.randint(0, 8), rng.randint(0, 80)
        val.add_sample(Sample("grow the number of members", [_tuple("clicks", clicks), _tuple("views", views)],
                              float(clicks)))
        val.add_sample(Sample("reach as many viewers as possible", [_tuple("clicks", clicks), _tuple("views", views)],
                              float(views)))
    val.fit()
    a = val.weights("grow the number of members", ["clicks", "views"])
    b = val.weights("reach as many viewers as possible", ["clicks", "views"])
    assert a["clicks"] > a["views"] and b["views"] > b["clicks"]


def test_hash_embedder_is_deterministic_and_shares_words():
    e = HashEmbedder(dim=64)
    x = e(["views of the post", "views of the page", "complaints"])
    assert torch.allclose(x[0], e(["views of the post"])[0])
    assert float(x[0] @ x[1]) > float(x[0] @ x[2])


# ============================================================================================ authority
def _drive(auth, values, ys, controls, version="v1"):
    out = []
    for i, (v, y, c) in enumerate(zip(values, ys, controls)):
        auth.note(f"e{i}", segment=0, group=f"g{i}", learned=v, baseline=0.0, controls=c, version=version)
    for i, y in enumerate(ys):
        d = auth.resolve(f"e{i}", y)
        if d is not None:
            out.append(d)
    return out


def test_authority_needs_a_value_better_than_every_control_and_is_revoked_when_it_turns_misleading():
    rng = random.Random(3)
    n = 240
    ys = [float(rng.randint(0, 5)) for _ in range(n)]
    good = [y + rng.gauss(0, 0.5) for y in ys]
    noise = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(n)]
    a = ConsequenceAuthority(2, AuthorityConfig(enabled=True))
    _drive(a, [rng.gauss(0, 1) for _ in range(n)], ys, noise)
    assert a.authority == 0.0                                        # an uninformative value: never promoted
    b = ConsequenceAuthority(2, AuthorityConfig(enabled=True))
    _drive(b, good, ys, noise)
    assert b.authority == 1.0 and any(h["reason"].startswith("baseline_tied") for h in b.history)
    # the same value matched by a control that is just as good: held
    c = ConsequenceAuthority(2, AuthorityConfig(enabled=True))
    _drive(c, good, ys, [[g, x[1]] for g, x in zip(good, noise)])
    assert c.authority == 0.0
    # after promotion the relationship reverses: revoked, evidence restarts
    ys2 = [float(rng.randint(0, 5)) for _ in range(n)]
    bad = [-y + rng.gauss(0, 0.5) for y in ys2]
    for i, (v, y) in enumerate(zip(bad, ys2)):
        b.note(f"f{i}", segment=0, group=f"h{i}", learned=v, baseline=0.0, controls=[0.0, 0.0], version="v2")
    for i, y in enumerate(ys2):
        b.resolve(f"f{i}", y)
    assert b.authority == 0.0 and b.n_revoked == 1
    forced = ConsequenceAuthority(2, AuthorityConfig(enabled=True, force=0.5))
    assert forced.authority == 0.5
    st = b.state_dict()
    b2 = ConsequenceAuthority(2, AuthorityConfig(enabled=True))
    b2.load_state_dict(json.loads(json.dumps(st)))
    assert b2.authority == b.authority and b2.n_revoked == 1


# ============================================================================================ hub
def _rec(i, ts, q_metrics, goal="grow members"):
    a = ActionSpec(action_id=f"act_{i:06d}x", operation="lab.act", modality="api", arguments={"channel": 0})
    d = Decision(decision_id=f"dec_{i}", ts=ts, objective_id="obj", chosen=a, candidates=[CandidateEvaluation(action=a)],
                 probabilities=[1.0], chosen_index=0)
    qs = [OutcomeQuery(query_id=f"q{i}_{m}", metric=f"feed.{m}.post_{a.action_id}", kind="count", horizon_s=60,
                       issued_at=ts, categories=["platform"], description=f"{m} of the post") for m in q_metrics]
    qs.append(OutcomeQuery(query_id=f"q{i}_goal", metric=f"lab.adopters.from.{a.action_id}", kind="count",
                           horizon_s=1e5, issued_at=ts, goal_relevant=True))
    res = ActionResult(action_id=a.action_id, status=ResultStatus.OK, started=ts, ended=ts, expected_outcomes=qs)
    return ExperienceRecord(exp_id=f"exp_{i}", objective_id="obj", decision=d, result=res, goal_text=goal)


def test_hub_follows_consequences_learns_their_value_and_gives_credit_only_with_authority():
    hub = FeedbackHub(cfg=HubConfig(), value_cfg=ValueConfig(enabled=True, refit_every=4, min_samples=4,
                                                             steps_per_fit=60, n_placebo=2),
                      authority_cfg=AuthorityConfig(enabled=True, note_after_s=100.0))
    rng = random.Random(5)
    recs = []
    for i in range(60):
        ts = 1000.0 * i
        r = _rec(i, ts, ("clicks", "views"))
        assert hub.on_result(r, now=ts) == 2                         # the goal question is not a consequence
        recs.append(r)
        adopt = rng.randint(0, 5)
        for q in r.result.expected_outcomes[:2]:
            v = adopt + rng.randint(0, 1) if "clicks" in q.metric else 50 + rng.randint(0, 30)
            ev = hub.on_outcome(q, OutcomeObservation(q.query_id, OutcomeStatus.OBSERVED, float(v),
                                                      observed_at=ts + 60), ts + 60)
            assert ev is not None and ev.origin["exp_id"] == r.exp_id and ev.metric in ("feed.clicks.*",
                                                                                          "feed.views.*")
        assert hub.credit_fn(r) is None                              # no authority yet
        hub.step(recs, ts + 200)
        r.decision.diagnostics = {STORED_KEY: {"verified_progress_delta": float(adopt)}}
        hub.step(recs, ts + 300)
    s = hub.summary()
    assert s["counters"]["notes"] == 60 and s["counters"]["targets"] == 60 and s["value_version"] >= 10
    w = hub.value.weights("grow members", ["feed.clicks.*", "feed.views.*"])
    assert w["feed.clicks.*"] > abs(w["feed.views.*"])
    assert hub.registry.get("feed.clicks.*").meaning == "clicks of the post"
    # re-measurements come from the obligation book, for the same artifact and metric
    due = hub.due(70_000.0)                                          # (within the 14-day following horizon)
    assert due and all(q.metric.startswith("feed.") for q in due)
    pend = _rec(99, 10 ** 6, ("clicks", "views"))
    hub.on_result(pend, now=10 ** 6)
    hub.authority.cfg.force = 1.0
    for q in pend.result.expected_outcomes[:2]:
        hub.on_outcome(q, OutcomeObservation(q.query_id, OutcomeStatus.OBSERVED, 4.0, observed_at=10 ** 6 + 60),
                       10 ** 6 + 60)
    v, label, ret = hub.credit_fn(pend)
    assert label == "consequence" and ret is False and math.isfinite(v)
    pend.decision.diagnostics = {STORED_KEY: {"verified_progress_delta": 1.0}}
    assert hub.credit_fn(pend) is None                               # verified progress final: verified wins
    assert any(r["type"] == "consequence_value" for r in hub.journal())


# ============================================================================================ template fix (RF)
def test_canonical_query_strips_artifact_ids_so_templates_never_name_an_earlier_artifact():
    from cam_live.predict.heads import ARTIFACT_PLACEHOLDER, canonical_query, is_template_metric
    from cam_live.predict.trust import is_level
    q1 = OutcomeQuery(query_id="q1", metric="discord.human_responses.1180123456789012345.1180987654321098765",
                      kind="count", horizon_s=21600)
    q2 = OutcomeQuery(query_id="q2", metric="discord.human_responses.1180123456789012345.1181111111111111111",
                      kind="count", horizon_s=21600)
    c1, c2 = canonical_query(q1, ["act_a1"]), canonical_query(q2, ["act_b2"])
    assert c1.metric == c2.metric == f"discord.human_responses.{ARTIFACT_PLACEHOLDER}.{ARTIFACT_PLACEHOLDER}"
    assert canonical_query(OutcomeQuery(query_id="q", metric="discord.invite_joins.xK3abQ9"), []).metric == \
        "discord.invite_joins.{artifact}"
    lab = OutcomeQuery(query_id="q", metric="lab.adopters.from.act_9f8e7d6c")
    assert canonical_query(lab, ["act_9f8e7d6c"]).metric == "lab.adopters.from.{action}"
    for keep in ("membership.confirmed", "observed.exec.modality.visual_heavy.n", "servicelab.healthy.cache",
                 "mech.r3", "channel.0.f1", "sw.pass_fraction"):
        assert canonical_query(OutcomeQuery(query_id="q", metric=keep), []).metric == keep
    assert is_template_metric(c1.metric) and not is_template_metric("membership.confirmed")
    assert not is_level(c1.metric) and is_level("membership.confirmed")



# ============================================================================================ R_psi extension (RF)
def test_pooled_meta_estimator_uses_a_provisional_value_only_when_given():
    from cam_live.diagnostics.collect import LabCollector
    from cam_live.diagnostics.world import LabConfig, LabWorld, lab_task
    from cam_live.reward import diagnose as dg
    ec = dg.ExperimentConfig(min_independent=2)
    model, store, clock, ml = dg.make_stack(0, ec, estimator="pooled_first_order", utility="direct",
                                            goal_coef=1.0, replay_matured=0)
    world = LabWorld(LabConfig(seed=5, n_channels=3, horizon_s=60 * 86400.0, budget=10 ** 5, target=10 ** 6,
                               outcome_horizon_s=10 * 86400.0), clock=clock)
    gen = torch.Generator().manual_seed(0)
    act = dg.model_policy(ml, store, gen)
    buf = []

    def on_step(rec):
        ml.internal_rewards([rec])
        buf.append(rec)
        if len(buf) >= 4:
            ml.policy_update(list(buf))
            buf.clear()
    LabCollector(store, max_context=ec.max_context).run(world, act, 24, seed=0, on_step=on_step,
                                                        task=lab_task(world, "obj_prov"), finish=False)
    ev = ml.events[-1]
    _, U0, _, st0 = ml._pool(ev)
    assert st0["provisional"] == 0 and U0 == []          # nothing verified yet: no pool without the hook
    ml.provisional_utility = lambda r: 0.5 if r.decision.chosen.operation == "lab.act" else None
    rows, U1, _, st1 = ml._pool(ev)
    assert st1["provisional"] > 0 and all(u == 0.5 for u in U1)
    assert all(r.decision.chosen.operation == "lab.act" for r in rows)


def test_verified_secondary_measures_become_objective_readings_only_when_signed():
    from cam_live.contracts import VerifiedOutcome
    hub = FeedbackHub()
    vo = VerifiedOutcome(objective_id="obj", status="pending", value=3.0, evaluated_at=100.0,
                         secondary=[Quantity("secondary.retention_7d", 0.5), Quantity("secondary.participation", 4.0)])
    assert hub.on_verified(vo, 100.0, checked=False) == 0
    assert hub.on_verified(vo, 100.0, checked=True) == 2
    assert hub.on_verified(vo, 100.0, checked=True) == 0                 # the same reading again: nothing
    vo2 = VerifiedOutcome(objective_id="obj", status="pending", value=3.0, evaluated_at=200.0,
                          secondary=[Quantity("secondary.participation", 6.0)])
    assert hub.on_verified(vo2, 200.0, checked=True) == 1
    ev = hub.ledger.events[-1]
    assert ev.metric == "verified.secondary.secondary.participation" and ev.delta == 2.0 and ev.verified
    assert ev.origin.get("exp_id", "") == ""                              # no decision is credited with it
    assert hub.registry.get(ev.metric).scope == "objective"


def test_level_only_objectives_train_on_intervals_never_on_the_change_after_one_decision():
    hub = FeedbackHub(cfg=HubConfig(targets="interval"),
                      value_cfg=ValueConfig(enabled=True, refit_every=4, min_samples=4, steps_per_fit=80, n_placebo=2),
                      authority_cfg=AuthorityConfig(enabled=True, note_after_s=10.0))
    rng = random.Random(9)
    level, recs = 0.0, []
    assert hub.on_level("obj", "grow members", level, 0.0) is None          # the first reading anchors
    for i in range(1, 80):
        ts = 1000.0 * i
        r = _rec(i, ts, ("joins", "views"))
        hub.on_result(r, now=ts)
        recs.append(r)
        joins = rng.randint(0, 3)
        for q in r.result.expected_outcomes[:2]:
            v = joins if "joins" in q.metric else rng.randint(0, 50)
            hub.on_outcome(q, OutcomeObservation(q.query_id, OutcomeStatus.OBSERVED, float(v), observed_at=ts + 60),
                           ts + 60)
        r.decision.diagnostics = {STORED_KEY: {"verified_progress_delta": 99.0}}   # the change after it: ignored
        hub.step(recs, ts + 100)
        level += joins
        row = hub.on_level("obj", "grow members", level, ts + 500)
        assert row is not None and row["level_change"] == joins and row["n_events"] == 2
    assert hub.counters["notes"] == 0 and hub.authority.validity.n_units == 0
    assert hub.credit_fn(recs[-1]) is None
    w = hub.value.weights("grow members", ["feed.joins.*", "feed.views.*"])
    assert w["feed.joins.*"] > abs(w["feed.views.*"])
    assert hub.on_level("obj", "grow members", level, 10.0) is None          # older than the latest: nothing
