"""L1 protocol helpers (crucible6/scripts/l1_common.py): seed-set disjointness and the preregistered statistics."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
C = pytest.importorskip("l1_common")


def test_seed_sets_disjoint_and_deterministic():
    tr = set(C.train_seeds())
    ev = C.eval_seeds(salt="secret-a")
    pv = C.eval_seeds(pilot=True)
    assert len(tr) == C.N_TRAIN_WORLDS and len(ev) == len(set(ev)) == C.N_EVAL_WORLDS
    assert not tr & set(ev) and not tr & set(pv) and not set(ev) & set(pv)
    assert all(s >= 2**31 for s in ev) and all(s < 2**31 for s in tr)
    assert ev == C.eval_seeds(salt="secret-a") != C.eval_seeds(salt="secret-b")
    assert C.seed_commitment(ev) != C.seed_commitment(C.eval_seeds(salt="secret-b"))


def test_paired_bootstrap_and_holm():
    g = np.random.default_rng(0)
    pos = C.paired_bootstrap(1.0 + g.normal(0, 1, 128))
    null = C.paired_bootstrap(g.normal(0, 1, 128))
    assert pos["ci95"][0] > 0 and pos["p_one_sided"] < 0.001
    assert null["ci95"][0] < 0 < null["ci95"][1]
    adj = C.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert adj["a"] == (pytest.approx(0.04), True)            # 4 * 0.01
    assert adj["c"] == (pytest.approx(0.09), False)           # max(0.04, 3 * 0.03) -> not rejected
    assert adj["b"][1] is False and adj["d"][1] is False      # step-down stops at the first non-rejection


def test_l1c_rule_margin_per_seed_and_survival_not_gating():
    P = pytest.importorskip("l1c_protocol")
    g = np.random.default_rng(0)
    W = 64

    def arm(mean, S, sd=5.0):
        return mean + g.normal(0, sd, (S, W))

    base = {"random": arm(0.5, 5, 1), "frozen": arm(0.8, 5, 1), "wait_only": np.zeros((1, W))}
    surv = {"trained": arm(150, 5), "random": arm(129, 5), "frozen": arm(129, 5), "wait_only": np.full((1, W), 300.0)}
    strong = P.decide({"ep_net_chem": dict(base, trained=arm(60, 5)), "ep_len": surv})
    assert strong["verdict"] == "PASS" and strong["per_seed_rule"]["positive_seeds"] == 5
    assert strong["survival_reported"]["ep_len"]["wait_only"]["delta"] < 0          # reported, not gating
    weak = P.decide({"ep_net_chem": dict(base, trained=arm(20, 5)), "ep_len": surv})   # below the margin 25
    assert weak["verdict"] == "FAIL"
    t = arm(60, 5)
    t[2:] = arm(-1, 3, 0.1)                                                           # only 2 seeds positive
    few = P.decide({"ep_net_chem": dict(base, trained=t), "ep_len": surv})
    assert few["per_seed_rule"]["positive_seeds"] == 2 and few["verdict"] == "FAIL"
    assert P.DECISION["min_effect"]["ep_net_chem"] == 25.0 and len(P.DECISION["tests"]) == 3
