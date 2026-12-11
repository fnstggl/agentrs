"""World model behaviour on a toy environment with hidden rules (no LLM, deterministic)."""
from __future__ import annotations

import random
import statistics

from swm2.wm import WorldModel
from swm2.wm.hypothesis import rule
from swm2.wm.model import WMConfig
from swm2.wm.proposers import ScriptedProposer
from swm2.wm.records import Transition

from .toyenv import ToyShop


def feed(wm, trs):
    return [wm.observe(tr) for tr in trs]


def test_scoring_is_total_and_counterexamples_are_listed():
    env = ToyShop()
    wm = WorldModel(proposers=[])
    feed(wm, env.stream(30, seed=3))
    h = rule("reward", [("eq", "action", "refund")], 1.0)
    rep = wm.test_hypothesis(h)  # scored against every recorded refund, without being added
    refunds = [tr for tr in wm.store.transitions if tr.action == "refund"]
    wrong = [tr.id for tr in refunds if tr.outcome["reward"] != 1.0]
    assert rep["n"] == len(refunds) and rep["wrong"] == len(wrong)
    assert set(rep["counterexample_ids"]) <= set(wrong) and rep["counterexample_ids"]
    assert rep["coverage"] == 1.0


def test_admission_gate_rejects_inconsistent_and_off_trigger_proposals():
    env = ToyShop()
    wm = WorldModel(proposers=[])
    feed(wm, env.stream(30, seed=3))
    bad = rule("status", [("eq", "action", "refund")], "err:not delivered")  # mostly wrong on the records
    good = rule("status", [("eq", "action", "refund"), ("eq", "order.status", "pending")], "err:not delivered")
    added = wm.add_hypotheses([bad, good], proposer="test")
    assert good.id in added and bad.id not in added
    assert any("inconsistent" in why for _, why in wm.proposal_log[-1]["rejected"])


def test_predict_abstains_without_evidence_and_learns_preconditions():
    env = ToyShop()
    wm = WorldModel()
    p0 = wm.predict(env.query(100), ["status"])["status"]
    assert not p0.has_value and p0.abstained
    feed(wm, env.stream(60, seed=1))
    for amount, status, total, want in [(100, "delivered", 1000, "ok"), (100, "pending", 1000, "err:not delivered"),
                                        (900, "delivered", 300, "err:exceeds total")]:
        tp = wm.predict(env.query(amount, status, total), ["status"])["status"]
        assert tp.value == want and not tp.abstained and tp.hypothesis_ids and tp.evidence_ids
    # the learned precondition is relational (amount vs this order's total), not a fixed number
    texts = [h.text() for h in wm.live("status", "refund") if wm.stats[h.id].n >= 5]
    assert any("args.amount > order.total" in t or "args.amount <= order.total" in t for t in texts)


def test_surprise_events_and_listener():
    env = ToyShop()
    wm = WorldModel()
    seen = []
    wm.subscribe(seen.append)
    rng = random.Random(0)
    for k in range(12):  # only small, deliverable refunds: the model learns "ok"
        feed(wm, env.episode(rng, k, f"a{k}", amount=20.0, status="delivered", total=1000.0))
    rep = wm.observe(env.episode(rng, 99, "b", amount=20.0, status="pending", total=1000.0)[1])
    kinds = {(e.kind, e.target) for e in rep.events}
    assert ("mispredicted", "status") in kinds
    ev = next(e for e in rep.events if e.kind == "mispredicted" and e.target == "status")
    assert ev.predicted == "ok" and ev.observed == "err:not delivered" and ev.score > 1.0
    assert ev.contract_kind == "error" and ev.new_hypothesis_ids  # the surprise triggered proposals
    assert seen[-len(rep.events):] == rep.events


def test_one_shot_exception_and_unaffected_hypotheses_untouched():
    env = ToyShop()
    wm = WorldModel()
    rng = random.Random(1)
    for k in range(15):
        feed(wm, env.episode(rng, k, f"a{k}", amount=20.0, status="delivered", total=1000.0))
    get_hyps = {h.id: (h.status, wm.stats[h.id].n, wm.stats[h.id].c) for h in wm.live(action="get_order")
                if h.action == "get_order"}  # (cross-action defaults are legitimately in scope of a refund)
    assert get_hyps
    # one counterexample: a pending order cannot be refunded
    wm.observe(env.episode(rng, 20, "x", amount=20.0, status="pending", total=1000.0)[1])
    tp = wm.predict(env.query(30, "pending", 1000), ["status"])["status"]
    assert tp.value == "err:not delivered"  # revised after ONE observation
    tp_ok = wm.predict(env.query(30, "delivered", 1000), ["status"])["status"]
    assert tp_ok.value == "ok" and not tp_ok.abstained  # the default survives where the exception does not apply
    # hypotheses about other actions were not touched by this revision
    after = {hid: (wm.hyps[hid].status, wm.stats[hid].n, wm.stats[hid].c) for hid in get_hyps}
    assert after == get_hyps


def test_drift_is_detected_and_represented_as_dated_rules():
    env = ToyShop(threshold=500, drift_at=200, threshold_after=100)
    wm = WorldModel()
    rng = random.Random(2)
    for k in range(60):  # amount 300 is fine before t=200 ...
        feed(wm, env.episode(rng, k, f"a{k}", amount=300.0, status="delivered", total=1000.0))
    for k in range(8):  # ... and penalised after
        feed(wm, env.episode(rng, 200 + k, f"b{k}", amount=300.0, status="delivered", total=1000.0))
    assert any(e.kind == "drift_suspected" and e.target == "reward" for e in wm.events)
    dated = [h for h in wm.live("reward", "refund") if h.temporal and wm.stats[h.id].n >= 3]
    assert any(h.open_future and h.pred.get("const") == 0.0 for h in dated)
    new = wm.predict(env.query(300, t=210), ["reward"])["reward"]
    assert new.value == 0.0
    old = wm.predict(env.query(300, t=50), ["reward"])["reward"]  # counterfactual: the past is still predicted
    assert old.value == 1.0


def test_experiment_selection_beats_random_probing():
    """Active identification of a hidden threshold: probes chosen by expected information gain (BALD) need far
    fewer observations than random probes until every grid point is predicted correctly."""

    def run(thr, strategy, seed=0, cap=40):
        env, wm, rng = ToyShop(threshold=thr), WorldModel(), random.Random(seed)
        grid = [env.query(float(a)) for a in range(10, 1001, 10)]
        for k, a in enumerate([50.0, 900.0]):
            wm.observe(env.transition_for(env.query(a), f"init{k}"))

        def solved():
            for qq in grid:
                tp = wm.predict(qq, ["reward"])["reward"]
                if tp.abstained or tp.value != env.refund_outcome(qq.pre, qq.args, 0)["reward"]:
                    return False
            return True

        steps = 0
        while not solved() and steps < cap:
            qq = wm.experiment_scores(grid, "reward")[0].query if strategy == "eig" else rng.choice(grid)
            wm.observe(env.transition_for(qq, f"p{steps}"))
            steps += 1
        return steps

    eig = [run(t, "eig") for t in (230, 75, 640)]
    rnd = [statistics.median(run(t, "random", s) for s in range(5)) for t in (230, 75, 640)]
    assert max(eig) <= 15 and sum(eig) < 0.5 * sum(rnd), (eig, rnd)


def test_counterfactual_probes_flip_learned_conditions():
    env = ToyShop()
    wm = WorldModel()
    feed(wm, env.stream(60, seed=5))
    base = env.query(150)
    probes = wm.propose_probes(base, "reward", controllable=["args.amount"])
    assert probes and all(set(p.query.pre) == set(base.pre) for p in probes)
    assert any(p.query.args["amount"] != 150 for p in probes)


def test_scripted_proposer_amend_and_contract():
    env = ToyShop()
    good = rule("reward", [("eq", "action", "refund"), ("gt", "args.amount", 200)], 0.0)
    unrelated = rule("reward", [("eq", "action", "refund"), ("eq", "order.status", "lost")], 1.0)  # silent on trigger
    sp = ScriptedProposer(lambda ev, m: [good, unrelated] if ev.target == "reward" else [])
    wm = WorldModel(proposers=[sp])
    rng = random.Random(4)
    for k, amt in enumerate([50.0, 60.0, 400.0, 70.0, 500.0]):
        get, ref = env.episode(rng, k, f"e{k}", amount=amt, status="delivered", total=1000.0)
        reward = ref.outcome.pop("reward")
        wm.observe(get)
        wm.observe(ref)
        wm.amend(ref.id, {"reward": reward})  # episode feedback arrives late
    assert good.id in wm.hyps and unrelated.id not in wm.hyps  # gate: must be right on the triggering case
    assert sp.calls > 0
    pred = wm.predict(env.query(450), ["status", "reward"])
    assert pred["reward"].value == 0.0 and good.id in pred["reward"].hypothesis_ids
    c = pred.to_contract()
    assert set(c) >= {"outcome_dist", "effects", "return_shape", "rule_ids", "confidence", "source"}
    assert c["source"] == "rules" and good.id in c["rule_ids"]


def test_retrieval_and_schema():
    env = ToyShop()
    wm = WorldModel()
    feed(wm, env.stream(50, seed=6))
    hits = wm.retrieve(keys=["action:refund", "path:order.status"], target="status")
    assert hits and all(h.target == "status" for h in hits)
    by_query = wm.retrieve(env.query(100, "pending"))
    assert by_query and all(h.applies(env.query(100, "pending")) for h in by_query)
    sch = wm.schema("refund")
    assert sch["n_observed"] > 0 and sch["errors"] and "amount" in sch["args"]
    assert "order_id" in sch["dependencies"]  # the id argument equals an observed entity id


def test_save_load_gives_identical_predictions(tmp_path):
    env = ToyShop(drift_at=60, threshold_after=100)
    wm = WorldModel()
    trs = env.stream(80, seed=7)
    for tr in trs:
        if "reward" in tr.outcome:
            r = tr.outcome.pop("reward")
            wm.observe(tr)
            wm.amend(tr.id, {"reward": r})
        else:
            wm.observe(tr)
    wm.save(tmp_path / "m")
    wm2 = WorldModel.load(tmp_path / "m")
    qs = [env.query(a, s, tot, t=t) for a in (20, 150, 250, 700) for s in ("delivered", "pending")
          for tot in (100, 1000) for t in (10, 90)]
    for qq in qs:
        assert wm.predict(qq).to_dict() == wm2.predict(qq).to_dict()
    # tampering with the stored evidence is detected on load (stats are recomputed, not trusted)
    import json
    hp = tmp_path / "m" / "hypotheses.json"
    hs = json.loads(hp.read_text())
    victim = next(h for h in hs if h["status"] != "retired" and h["stats"]["n"] > 2)
    victim["stats"]["correct"] -= 1
    hp.write_text(json.dumps(hs))
    try:
        WorldModel.load(tmp_path / "m")
        raise AssertionError("tampered stats were accepted")
    except ValueError:
        pass


def test_calibration_and_config_are_exposed():
    env = ToyShop()
    wm = WorldModel(config=WMConfig(abstain_below=0.9))
    feed(wm, env.stream(30, seed=8))
    cal = wm.calib.summary()
    assert "status|refund" in cal and 0.0 <= cal["status|refund"]["ece"] <= 1.0
    tp = wm.predict(env.query(150), ["reward"])["reward"]
    assert tp.abstained == (tp.confidence < 0.9)


def test_novel_action_gets_cross_action_default():
    wm = WorldModel()
    for k in range(20):
        a = f"tool_{k % 5}"
        wm.observe(Transition(id=f"t{k}", episode=f"e{k}", step=0, action=a, args={}, pre={},
                              outcome={"status": "ok"}, t=k))
    tp = wm.predict(Transition(id="n", episode="n", step=0, action="brand_new_tool", args={}, pre={},
                               outcome={}, t=30).query(), ["status"])["status"]
    assert tp.value == "ok" and not tp.abstained  # transfer: tools usually work


def test_save_load_restores_calibration_and_continues_identically(tmp_path):
    """Predictions AND calibration are identical after save/load, and stay identical as both models go on
    observing (the running calibration sums are restored, not reset)."""
    env = ToyShop(drift_at=50, threshold_after=100)
    trs = env.stream(70, seed=4)
    wm = WorldModel()
    for tr in trs[:100]:
        wm.observe(tr)
    before = wm.calib.summary()
    assert before and any(r["n"] > 0 for r in before.values())
    wm.save(tmp_path / "m")
    wm2 = WorldModel.load(tmp_path / "m")
    assert wm2.calib.summary() == before
    assert wm2.calib.state() == wm.calib.state()
    assert wm2.summary() == wm.summary()  # proposal counts and event counts included
    qs = [env.query(a, s, tot, t=t) for a in (20, 150, 250, 700) for s in ("delivered", "pending")
          for tot in (100, 1000) for t in (10, 90)]
    for qq in qs:
        assert wm.predict(qq).to_dict() == wm2.predict(qq).to_dict()
    for tr in trs[100:]:  # both continue; every report and the calibration stay identical
        r1, r2 = wm.observe(tr), wm2.observe(tr)
        assert r1.prediction.to_dict() == r2.prediction.to_dict()
        assert [e.to_dict() for e in r1.events] == [e.to_dict() for e in r2.events]
    assert wm2.calib.summary() == wm.calib.summary() and wm2.calib.state() == wm.calib.state()
    # a second round trip (of the continued model) is byte-identical in every stored file
    wm.save(tmp_path / "a")
    wm2.save(tmp_path / "b")
    for f in sorted(p.name for p in (tmp_path / "a").iterdir()):
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes(), f


def test_read_classifier_is_pluggable_and_defaults_to_prefixes():
    import copy

    from swm2.wm.features import EpisodeState
    from swm2.wm.model import ReadClassifier

    wm = WorldModel()
    assert wm.is_read("get_order") and not wm.is_read("refund")
    assert not wm.is_read("spotify.show_song")  # the prefix rule calls AppWorld keys writes
    appworld_like = lambda key: key.split(".", 1)[-1].startswith(("show_", "search_", "get_"))  # noqa: E731
    wm2 = WorldModel(is_read=appworld_like)
    assert wm2.is_read("spotify.show_song") and not wm2.is_read("spotify.like_song")
    assert isinstance(wm2.is_read, ReadClassifier) and copy.deepcopy(wm2).is_read is wm2.is_read  # shared
    st = EpisodeState(is_read=wm2.is_read)
    st.observe("spotify.show_song", {}, "Song 12")
    assert st.scalars == {"ret.spotify.show_song": "Song 12"}
    st0 = EpisodeState()
    st0.observe("spotify.show_song", {}, "Song 12")
    assert st0.scalars == {}  # default (prefix) behaviour unchanged
