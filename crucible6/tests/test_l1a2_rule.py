"""L1-A2 decision rule (crucible6.evalx.l1a2.decide): hierarchical bootstrap goldens, minimum effects, WAIT-only
gating, learner-seed variation, Holm, the registration check, and the reviewer's reflex + WAIT-only FAILING the rule
through the real harness on L1-A TRAINING worlds (never the sealed set)."""
from __future__ import annotations

import copy
import json
import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from crucible6.evalx import l1a2 as P  # noqa: E402
from crucible6.evalx import l1a2_registry as REG  # noqa: E402


def test_splitmix64_reference_and_resample_golden():
    assert P.mix64_py(0x9E3779B97F4A7C15) == 0xE220A8397B1DCDAF       # first SplitMix64 output for seed 0 (Vigna)
    z = np.array([0, 1, 2 ** 64 - 1, 0x9E3779B97F4A7C15], np.uint64)
    assert [int(v) for v in P._mix64(z)] == [P.mix64_py(int(v)) for v in z]
    assert P.stream_base("golden") == 11249311508802197213
    assert P.resample_indices("golden", 2, 5).tolist() == [[3, 4, 2, 3, 3], [2, 4, 3, 0, 2]]
    idx = P.resample_indices("uniformity", 4000, 5)
    counts = np.bincount(idx.ravel(), minlength=5) / idx.size
    assert np.all(np.abs(counts - 0.2) < 0.01)


def golden_scores():
    cand = np.array([[30., 40., 50., 60.], [20., 35., 45., 55.], [40., 50., 60., 70.]])
    rnd = np.array([[0., 1., -1., 2.], [1., 0., 0., -2.], [0., 2., 1., 0.]])
    frz = np.array([[-1., 0., 1., 0.], [2., 1., 0., 0.], [0., 0., -1., 1.]])
    lc = np.array([[310., 330., 320., 340.], [305., 325., 315., 335.], [320., 340., 330., 350.]])
    return {"ep_net_chem": {"trained": cand, "random": rnd, "frozen": frz, "wait_only": np.zeros((1, 4))},
            "ep_len": {"trained": lc, "random": np.full((3, 4), 129.), "frozen": np.full((3, 4), 130.),
                       "wait_only": np.full((1, 4), 300.)}}


def test_hierarchical_bootstrap_golden():
    dec = P.decide(golden_scores(), dict(P.DECISION, bootstrap_resamples=2000))
    t = dec["tests"]
    assert dec["verdict"] == "PASS"
    assert t["ep_net_chem_vs_random"]["delta"] == pytest.approx(45.916666666666664)
    assert t["ep_net_chem_vs_random"]["ci95"] == pytest.approx([32.25, 59.83541666666666])
    assert t["ep_net_chem_vs_frozen"]["ci95"] == pytest.approx([32.25, 59.58541666666666])
    assert t["ep_net_chem_vs_wait_only"]["ci95"] == pytest.approx([32.5, 60.0])
    assert t["ep_len_vs_wait_only"]["delta"] == pytest.approx(26.666666666666686)
    assert t["ep_len_vs_wait_only"]["ci95"] == pytest.approx([14.166666666666686, 39.166666666666686])
    assert t["ep_net_chem_vs_frozen"]["p_one_sided"] == pytest.approx(3 / 2001)
    assert t["ep_len_vs_wait_only"]["p_one_sided"] == pytest.approx(12 / 2001)
    assert t["ep_net_chem_vs_random"]["p_holm"] == pytest.approx(4 * 2 / 2001)     # Holm step-down (monotone)
    assert t["ep_len_vs_wait_only"]["p_holm"] == pytest.approx(12 / 2001)
    assert P.decide(golden_scores(), dict(P.DECISION, bootstrap_resamples=2000)) == dec   # deterministic


def test_hierarchical_replicates_basic_properties():
    x = np.full((5, 7), 3.0)
    r = P.hierarchical_replicates({"a": x, "b": x[:1]}, 500, "props")
    assert np.allclose(r["a"], 3.0) and np.allclose(r["b"], 3.0)          # constant data: degenerate distribution
    g = np.random.default_rng(0)
    y = g.normal(10, 2, (5, 64))
    r = P.hierarchical_replicates({"a": y}, 4000, "props2")
    assert abs(r["a"].mean() - y.mean()) < 0.05
    seed_only = P.hierarchical_replicates({"a": np.repeat(y.mean(1, keepdims=True), 64, 1)}, 4000, "props3")["a"]
    assert seed_only.std() > 0                                             # seed variation enters the CI
    with pytest.raises(ValueError):
        P.hierarchical_replicates({"a": np.zeros((2, 3)), "b": np.zeros((2, 4))}, 10, "x")


def synthetic(cand_net, cand_len, W=128, seed=0, noise=20.0):
    """Synthetic per-(seed, world) scores: controls like the measured random/frozen/WAIT-only on training worlds."""
    g = np.random.default_rng(seed)
    S = np.asarray(cand_net).shape[0]
    net = {"trained": np.asarray(cand_net, float)[:, None] + g.normal(0, noise, (S, W)),
           "random": g.normal(-0.5, 2.0, (5, W)), "frozen": g.normal(-0.8, 2.0, (5, W)), "wait_only": np.zeros((1, W))}
    ln = {"trained": np.asarray(cand_len, float)[:, None] + g.normal(0, noise, (S, W)),
          "random": g.normal(129, 5, (5, W)), "frozen": g.normal(129, 5, (5, W)), "wait_only": np.full((1, W), 300.)}
    return {"ep_net_chem": net, "ep_len": ln}


def test_rule_passes_a_genuine_learner_and_rejects_below_margin_effects():
    assert P.decide(synthetic([60] * 5, [340] * 5))["verdict"] == "PASS"
    d = P.decide(synthetic([20] * 5, [340] * 5))                         # energy effect below the 25-unit margin
    assert d["verdict"] == "FAIL" and not d["tests"]["ep_net_chem_vs_random"]["pass"]
    assert d["tests"]["ep_len_vs_wait_only"]["pass"]
    d = P.decide(synthetic([60] * 5, [305] * 5))                         # survival effect below the 10-tick margin
    assert d["verdict"] == "FAIL" and not d["tests"]["ep_len_vs_wait_only"]["pass"]


def test_rule_rejects_wait_only_and_the_reflex_profile():
    W = 128
    g = np.random.default_rng(1)
    s = synthetic([0] * 5, [300] * 5, W=W)
    s["ep_net_chem"]["trained"] = np.zeros((1, W))                       # WAIT-only as the candidate
    s["ep_len"]["trained"] = np.full((1, W), 300.)
    d = P.decide(s)
    assert d["verdict"] == "FAIL" and not any(t["pass"] for t in d["tests"].values())
    # reflex profile measured on training worlds: net chemical ~ -2, survival ~156, huge gross energy_in (unused)
    r = synthetic([-2] * 5, [156] * 5, W=W, noise=5.0)
    r["ep_energy_in"] = {"trained": g.normal(222, 30, (5, W))}
    d = P.decide(r)
    assert d["verdict"] == "FAIL" and not any(t["pass"] for t in d["tests"].values())


def test_learner_seed_variation_counts():
    """One very good seed and four null seeds: the mean clears the margin and L1-A's world-only bootstrap of
    seed-averaged scores would call it significant, but the hierarchical bootstrap does not."""
    s = synthetic([200, 0, 0, 0, 0], [500, 300, 300, 300, 300], noise=5.0)
    d = P.decide(s)
    t = d["tests"]["ep_net_chem_vs_random"]
    assert t["delta"] > 25 and t["ci95"][0] < 25 and d["verdict"] == "FAIL"
    diff = s["ep_net_chem"]["trained"].mean(0) - s["ep_net_chem"]["random"].mean(0)
    g = np.random.default_rng(0)
    world_only = np.percentile(diff[g.integers(0, len(diff), (4000, len(diff)))].mean(1), 2.5)
    assert world_only > 25                                               # the old analysis would have been fooled
    assert P.decide(synthetic([200, 150, 120, 180, 160], [500] * 5, noise=5.0))["verdict"] == "PASS"


def test_holm():
    adj = P.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5}, 0.05)
    assert adj["a"] == (pytest.approx(0.04), True)
    assert adj["c"] == (pytest.approx(0.09), False)
    assert adj["b"][1] is False and adj["d"][1] is False


def test_validity_flags_mismatches_unrecorded_and_bound_violations():
    ev = {"recorded": np.ones((1, 2, 4), bool), "ep_len": np.full((1, 2, 4), 300), "ep_net_chem": np.zeros((1, 2, 4))}
    ok = {k: 0 for k in P.CHECK_KEYS}
    assert P.validity({"a": [ev]}, ok)["valid"]
    assert not P.validity({"a": [ev]}, dict(ok, carry_mismatch=1))["valid"]
    bad = dict(ev, ep_len=np.full((1, 2, 4), 301))
    assert P.validity({"a": [bad]}, ok)["survival_bound_violations"] == 8
    unrec = dict(ev, recorded=np.zeros((1, 2, 4), bool))
    assert not P.validity({"a": [unrec]}, ok)["valid"]


def test_registry_entry_and_registration_check(tmp_path):
    e = REG.registry_entry(code_commit="abc")
    assert e["id"] == P.EXPERIMENT_ID and e["protocol_sha256"] == P.protocol_sha256()
    assert e["decision_rule"]["min_effect"] == {"ep_net_chem": 25.0, "ep_len": 10.0}
    assert e["seeds"]["learner_seeds"] == [0, 1, 2, 3, 4] and e["seeds"]["sealed_eval_world_seeds"]["count"] == 256
    assert e["seeds"]["sealed_eval_world_seeds"]["sha256_commitment"].startswith("PENDING")
    path = tmp_path / "reg.json"

    def write(entry):
        path.write_text(json.dumps({"experiments": [{"id": "other"}, entry]}))
        return path

    with pytest.raises(ValueError, match="not registered yet"):
        REG.check_registered(write(e))                                   # still PROPOSED
    reg = dict(copy.deepcopy(e), status="REGISTERED", registered_at="2026-12-06T06:00:00+00:00")
    with pytest.raises(ValueError, match="commitment"):
        REG.check_registered(write(reg))                                 # commitment not recorded yet
    reg["seeds"]["sealed_eval_world_seeds"]["sha256_commitment"] = "ab" * 32
    assert REG.check_registered(write(reg))["id"] == P.EXPERIMENT_ID
    with pytest.raises(ValueError, match="protocol_sha256"):
        REG.check_registered(write(dict(reg, protocol_sha256="0" * 64)))
    tampered = copy.deepcopy(reg)
    tampered["decision_rule"]["min_effect"]["ep_net_chem"] = 5.0
    with pytest.raises(ValueError, match="minimum effects"):
        REG.check_registered(write(tampered))


def test_protocol_hash_changes_with_any_decision_number(monkeypatch):
    h = P.protocol_sha256()
    monkeypatch.setitem(P.DECISION, "min_effect", {"ep_net_chem": 24.0, "ep_len": 10.0})
    assert P.protocol_sha256() != h


@pytest.fixture(scope="module")
def training_world_evals():
    """Reviewer reflexes, WAIT-only and the controls through the L1-A2 harness on 8 L1-A TRAINING worlds."""
    from crucible6.env.pool import WorldPool
    from crucible6.evalx import l1a2_harness as H
    from crucible6.evalx.l1a2_policies import Reflex, WaitOnly
    from crucible6.learn import Frozen, PPOHParams, PPORNN, RandomPolicy
    cfg = P.CFG
    pool = WorldPool.build(cfg, [1_000_000 + i for i in range(8)], workers=8, cache_dir=None)
    fe = H.make_functional(cfg, pool)
    hp = PPOHParams(lr=3e-4, anneal_lr=True, anneal_updates=1230, ent_coef=0.05, conv_channels=16)
    net = PPORNN(cfg, 0, hp=hp)
    rnd, spam = RandomPolicy(cfg, 0), Reflex(cfg, 0, "react_spam")
    runs = [("wait_only", 0, WaitOnly(cfg, 0), {}, 1)]
    for s in (0, 1, 2):
        runs += [("random", s, rnd, {}, 1), ("frozen", s, net, Frozen(cfg, s, hp=hp).init()["params"], 1),
                 ("react_spam", s, spam, {}, 1)]
    evals, _, checks = H.evaluate_arms(fe, runs)
    return evals, checks


def test_reviewer_reflex_and_wait_only_fail_the_rule_on_training_worlds(training_world_evals):
    evals, checks = training_world_evals
    v = P.validity(evals, checks)
    assert v["valid"] and v["checked"]["energy_checked"] > 1000
    controls = {k: evals[k] for k in P.CONTROLS}
    spam = P.decide(P.scores_from_evals(dict(controls, react_spam=evals["react_spam"])), candidate="react_spam")
    wait = P.decide(P.scores_from_evals(dict(controls)), candidate="wait_only")
    assert spam["verdict"] == "FAIL" and wait["verdict"] == "FAIL"
    assert not spam["tests"]["ep_len_vs_wait_only"]["pass"] and not wait["tests"]["ep_len_vs_wait_only"]["pass"]
    gross = lambda arm: np.mean([P.per_world_scores(ev, "ep_energy_in").mean() for ev in evals[arm]])  # noqa: E731
    net = lambda arm: np.mean([P.per_world_scores(ev, "ep_net_chem").mean() for ev in evals[arm]])  # noqa: E731
    assert gross("react_spam") > 10 * max(gross("random"), 1.0)          # the old metric is fooled ...
    assert net("react_spam") < P.DECISION["min_effect"]["ep_net_chem"]   # ... the net metric is not
    assert spam["tests"]["ep_len_vs_wait_only"]["delta"] < -100          # the reflex dies long before WAIT-only
