"""L2 statistics (l2.stats; contract v4 7.1; D6-72 ruling 3; D6-74 rulings 4-5): hierarchical bootstrap over seeds x
worlds (the L1-A2 code), Holm within each metric, the >= 4 of 5 per-seed sign criterion, both halves gating, missing
arms, unset margins and NaN worlds; and the declared gating controls."""
import numpy as np
import pytest

from crucible6.evalx import l1a2 as L
from crucible6.evalx.l2 import protocol as PRO
from crucible6.evalx.l2 import stats as ST


def _decision(n=2000, mp=0.05, mi=1.0):
    d = PRO.decision_template()
    d["bootstrap_resamples"] = n
    d["bootstrap_stream"] = "crucible6/L2/test/bootstrap/v1"
    d["min_effect"] = {"P": mp, "I": mi}
    return d


def _tables(rng, W=24, p_gain=0.5, i_gain=10.0, seeds=5):
    P = {"trained": -0.3 + p_gain + 0.05 * rng.standard_normal((seeds, W))}
    for c in PRO.P_GATING_CONTROLS:
        s = seeds if c in ("frozen", "model_free_probe", "shuffled_mechanism") else 1
        P[c] = -0.3 + 0.05 * rng.standard_normal((s, W))
    I = {"trained": i_gain + rng.standard_normal((seeds, W))}
    for c in PRO.I_GATING_CONTROLS:
        I[c] = rng.standard_normal((seeds if c != "random" else 5, W))
    return {"P": P, "I": I}


def test_declared_controls():
    assert "marginal_conditional" in PRO.P_GATING_CONTROLS                     # D6-74 ruling 4
    assert set(PRO.P_GATING_CONTROLS) == {"frozen", "model_free_probe", "shuffled_mechanism", "persistence", "marginal",
                                          "marginal_conditional"}
    assert set(PRO.I_GATING_CONTROLS) == {"random", "frozen", "shuffled_mechanism"}
    assert PRO.PRIMARY_SOURCES == ("lab",) and PRO.PRIMARY_P == "P_primary"
    t = PRO.decision_template()
    assert t["min_effect"] == {"P": None, "I": None} and t["per_seed"]["min_positive_seeds"] == 4
    assert [c for _, c in t["tests"]["P"]] == list(PRO.P_GATING_CONTROLS)


def test_clear_gain_passes_both_halves_and_matches_the_l1a2_machinery():
    rng = np.random.default_rng(0)
    sc = _tables(rng)
    d = _decision()
    res = ST.decide(sc, d)
    assert res["verdict"] == "PASS" and res["halves"] == {"P": "PASS", "I": "PASS"}
    t = res["P"]["tests"]["P:trained_vs_persistence"]
    reps = L.hierarchical_replicates({a: sc["P"][a] for a in ["trained"] + list(PRO.P_GATING_CONTROLS)}, 2000,
                                     f"{d['bootstrap_stream']}/P")
    dd = reps["trained"] - reps["persistence"]
    assert t["p_one_sided"] == pytest.approx(float((1 + np.sum(dd - 0.05 <= 0)) / 2001))
    assert t["ci95"] == pytest.approx(list(np.percentile(dd, [2.5, 97.5])))
    assert t["per_seed_rule"]["positive_seeds"] == 5 and not t["per_seed_rule"]["paired_by_seed"]
    assert res["P"]["tests"]["P:trained_vs_frozen"]["per_seed_rule"]["paired_by_seed"]
    assert ST.decide(sc, d) == res                                                  # deterministic streams


def test_one_half_failing_is_not_passed_and_reported():
    rng = np.random.default_rng(1)
    sc = _tables(rng, i_gain=0.0)
    res = ST.decide(sc, _decision())
    assert res["halves"] == {"P": "PASS", "I": "FAIL"} and res["verdict"] == "NOT_PASSED"


def test_the_per_seed_rule_can_fail_a_test_the_bootstrap_passes():
    rng = np.random.default_rng(2)
    sc = _tables(rng)
    # two of five seeds just below the controls' means, three far above: the mean gain stays large and the
    # bootstrap passes (a replicate falls below the margin only when it draws the two bad seeds alone)
    low = min(float(np.mean(sc["P"][c])) for c in PRO.P_GATING_CONTROLS) - 0.01
    sc["P"]["trained"][:2] = low
    sc["P"]["trained"][2:] = 3.0
    d = _decision()
    d["tests"]["P"] = [["trained", "persistence"]]                                   # one test: no Holm factor
    res = ST.decide(sc, d)
    t = res["P"]["tests"]["P:trained_vs_persistence"]
    assert t["ci95_lo_minus_margin"] > 0 and t["p_holm"] < 0.05
    assert t["per_seed_rule"]["positive_seeds"] == 3 and not t["pass"] and res["halves"]["P"] == "FAIL"


def test_holm_is_within_each_metric():
    rng = np.random.default_rng(3)
    res = ST.decide(_tables(rng), _decision())
    for m, ctrls in (("P", PRO.P_GATING_CONTROLS), ("I", PRO.I_GATING_CONTROLS)):
        pv = {k: t["p_one_sided"] for k, t in res[m]["tests"].items()}
        assert len(pv) == len(ctrls)
        adj = L.holm(pv, 0.05)
        assert all(res[m]["tests"][k]["p_holm"] == adj[k][0] for k in pv)


def test_missing_arms_unset_margins_and_nan_worlds():
    rng = np.random.default_rng(4)
    sc = _tables(rng)
    sc["P"].pop("model_free_probe")
    sc["P"].pop("shuffled_mechanism")
    res = ST.decide(sc, _decision())
    assert res["P"]["verdict"] == "INCOMPLETE" and res["verdict"] == "INCOMPLETE"
    assert res["P"]["missing_arms"] == ["model_free_probe", "shuffled_mechanism"]
    with pytest.raises(ValueError):
        ST.decide(sc, PRO.decision_template())                                     # margins not registered
    sc = _tables(rng)
    for a in sc["P"]:
        sc["P"][a] = np.array(sc["P"][a], copy=True)
    sc["P"]["marginal"][:, 3] = np.nan                                              # a world without primary entries
    res = ST.decide(sc, _decision())
    assert res["P"]["dropped_worlds"] == 1 and res["P"]["n_worlds"] == 23
    assert ST.decide({"I": sc["I"]}, _decision())["halves"]["P"] == "NOT_SCORED"


def test_tables_from_summaries_and_intake():
    sm = {"per_world": {"w0": {"x": {"P_primary": -0.5}}, "w1": {"x": {"P_primary": None}}}}
    sm2 = {"per_world": {"w0": {"x": {"P_primary": -0.25}}, "w1": {"x": {"P_primary": -1.0}}}}
    tab = ST.p_table([sm, sm2], "x")
    assert tab.shape == (2, 2) and np.isnan(tab[0, 1]) and tab[1, 0] == -0.25
    assert ST.i_table([[1, None], [2.5, 3]]).tolist()[1] == [2.5, 3.0]
