"""Estimators of the continual protocol on synthetic cases with known answers (docs/CONTINUAL_PROTOCOL.md 3-6):
CRIT-B, acquisition intervals (zero-shot, acquired, censored, unmeasured checkpoints), Kaplan-Meier restricted means,
the floored forward-transfer ratio (bounded, never infinite or undefined; NOT ESTIMABLE when everything is censored),
lifetime transfer, the crossed two-way cluster bootstrap, retention states and change classes."""
import math

import numpy as np
import pytest

from crucible6.continual import estimators as E

W = 32


def _rates(base, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(base + rng.normal(0, 0.02, W), 0, 1)


# ------------------------------------------------------------------------------------------------ CRIT-B
def test_crit_b_met_when_excess_is_large_everywhere():
    ctrl = {"random": _rates(0.05, 1), "wait_only": _rates(0.02, 2)}
    out = E.crit_b(_rates(0.45, 3), ctrl, "t/critb/1")
    assert out["met"] is True and out["status"] == "MET"
    assert out["tests"]["random"]["ci95"][0] > 0.05 and out["excess"] >= 0.25


def test_crit_b_not_met_below_theta_even_if_significant():
    ctrl = {"random": _rates(0.05, 1), "wait_only": _rates(0.02, 2)}
    out = E.crit_b(_rates(0.25, 3), ctrl, "t/critb/2")            # excess vs random about 0.20 < theta
    assert out["tests"]["random"]["pass_ci"] and not out["tests"]["random"]["pass_theta"]
    assert out["met"] is False and out["status"] == "NOT_MET"


def test_crit_b_needs_half_of_the_worlds():
    ctrl = {"random": np.zeros(W), "wait_only": np.zeros(W)}
    cand = np.zeros(W)
    cand[:12] = 0.8                                                # mean 0.3 but only 37.5% of worlds ahead
    out = E.crit_b(cand, ctrl, "t/critb/3")
    assert out["tests"]["random"]["pass_theta"] and not out["tests"]["random"]["pass_worlds"]
    assert out["met"] is False


def test_crit_b_drops_nan_worlds_and_reports_unmeasured():
    ctrl = {"random": np.full(W, 0.0), "wait_only": np.full(W, 0.0)}
    cand = np.full(W, 0.6)
    cand[:3] = np.nan
    out = E.crit_b(cand, ctrl, "t/critb/4")
    assert out["n_worlds"] == W - 3 and out["dropped_worlds"] == 3 and out["met"]
    empty = E.crit_b(np.full(4, np.nan), {"random": np.zeros(4)}, "t/critb/5")
    assert empty["status"] == "UNMEASURED" and empty["met"] is None


def test_crit_b_is_deterministic():
    ctrl = {"random": _rates(0.05, 1), "wait_only": _rates(0.02, 2)}
    a = E.crit_b(_rates(0.33, 3), ctrl, "t/critb/6")
    b = E.crit_b(_rates(0.33, 3), ctrl, "t/critb/6")
    assert a == b


# ------------------------------------------------------------------------------------------------ acquisition
GRID = [0, 1000, 3000, 10000]


def test_acquisition_interval_zero_shot_and_censoring():
    a = E.acquisition(GRID, [False, False, True, True], budget=10000, prior=50000)
    assert a["status"] == "acquired" and a["time"] == 3000 and a["interval"] == [1000, 3000]
    assert a["lifetime_interval"] == [51000, 53000] and a["event"] == 1
    z = E.acquisition(GRID, [True, False, True, True], budget=10000)
    assert z["status"] == "zero_shot" and z["time"] == 0 and z["interval"] == [0, 0]
    c = E.acquisition(GRID, [False] * 4, budget=10000)
    assert c["status"] == "censored" and c["event"] == 0 and c["time"] == 10000 and c["interval"] is None
    assert "budget" in c["censored_reason"]
    t = E.acquisition([0, 1000, 2500], [False, False, False], budget=10000, completed=False)
    assert t["status"] == "censored" and t["time"] == 2500 and "stopped" in t["censored_reason"]


def test_acquisition_skips_unmeasured_checkpoints():
    a = E.acquisition(GRID, [False, None, True, True], budget=10000)
    assert a["interval"] == [0, 3000]                             # the last MEASURED not-met checkpoint
    b = E.acquisition(GRID, [None, None, None, True], budget=10000)
    assert b["status"] == "acquired" and b["interval"] == [0, 10000]
    c = E.acquisition(GRID, [False, False, None, None], budget=10000)
    assert c["status"] == "censored" and c["time"] == 1000 and "unmeasured" in c["censored_reason"]


def test_acquisition_rejects_bad_grids():
    with pytest.raises(ValueError):
        E.acquisition([5, 10], [False, True], budget=10)
    with pytest.raises(ValueError):
        E.acquisition([0, 10, 10], [False, False, True], budget=10)


def test_acquisition_carries_compute_at_the_event():
    a = E.acquisition(GRID, [False, True, True, True], budget=10000, cpu=[1.0, 2.0, 3.0, 4.0],
                      flops=[None, 5.0, 6.0, 7.0])
    assert a["cpu_at_event"] == 2.0 and a["flops_at_event"] == 5.0


# ------------------------------------------------------------------------------------------------ KM / RMST
def _u(t, event=1, status=None, lower=None, prior=0):
    st = status or ("zero_shot" if event and t == 0 else ("acquired" if event else "censored"))
    return {"event": int(event), "time": t, "lower": t if lower is None else lower, "status": st, "prior": prior}


def test_rmst_equals_the_mean_without_censoring():
    k = E.km([100, 200, 300], [1, 1, 1])
    assert E.rmst(k, 1000) == pytest.approx(200.0)


def test_rmst_with_censoring_at_tau_is_the_mean_of_min_t_tau():
    k = E.km([100, 300, 1000], [1, 1, 0])
    assert E.rmst(k, 1000) == pytest.approx((100 + 300 + 1000) / 3)


def test_rmst_with_early_censoring_uses_kaplan_meier():
    k = E.km([100, 50, 300], [1, 0, 1])                           # S = 1 -> 0.5 at 100 -> 0 at 300
    assert E.rmst(k, 1000) == pytest.approx(100 + 200 * 0.5)


def test_zero_shot_events_contribute_zero_and_the_floor_charges_r0():
    us = [_u(0), _u(0), _u(400)]
    assert E.restricted_cost(us, 1000) == pytest.approx(400 / 3)
    assert E.restricted_cost(us, 1000, floor=100) == pytest.approx((100 + 100 + 400) / 3)


# ------------------------------------------------------------------------------------------------ transfer
TAU, R0 = 100_000.0, 1_000.0


def test_transfer_plain_ratio_without_censoring():
    out = E.transfer([_u(10_000), _u(10_000)], [_u(5_000), _u(5_000)], TAU, R0)
    assert out["estimable"] and out["estimate"] == pytest.approx(2.0)
    assert out["difference"] == pytest.approx(5_000.0) and out["median_ratio"] == pytest.approx(2.0)


def test_transfer_zero_shot_is_finite_and_conservative():
    out = E.transfer([_u(10_000)] * 3, [_u(0)] * 3, TAU, R0)
    assert out["estimate"] == pytest.approx(10.0)                 # 1e4 / r0, never infinite
    assert out["zero_shot_share_cond"]["rate"] == 1.0
    assert out["difference"] == pytest.approx(10_000.0)


def test_transfer_bounds_ceiling_and_floor():
    up = E.transfer([_u(TAU, 0)] * 2, [_u(0)] * 2, TAU, R0)
    assert up["estimate"] == pytest.approx(TAU / R0) and up["at_ceiling"] and up["bounds"] == [0.01, 100.0]
    down = E.transfer([_u(0)] * 2, [_u(TAU, 0)] * 2, TAU, R0)
    assert down["estimate"] == pytest.approx(R0 / TAU) and down["at_floor"]
    for o in (up, down):
        assert math.isfinite(o["estimate"])


def test_transfer_not_estimable_when_everything_is_censored():
    out = E.transfer([_u(TAU, 0)] * 3, [_u(TAU, 0)] * 3, TAU, R0)
    assert out["estimable"] is False and out["estimate"] is None and "censored" in out["reason"]
    assert out["censored_share_cond"]["rate"] == 1.0


def test_transfer_lifetime_charges_prior_experience():
    ref = [_u(20_000), _u(20_000)]
    cond = [_u(5_000, prior=35_000), _u(5_000, prior=35_000)]
    out = E.transfer(ref, cond, TAU, R0)
    assert out["estimate"] == pytest.approx(4.0)
    assert out["lifetime"] == pytest.approx(20_000 / 40_000)     # a jump-start that costs more in total


def test_transfer_interval_censoring_bracket():
    ref = [_u(10_000, lower=3_000)]
    cond = [_u(3_000, lower=1_000)]
    out = E.transfer(ref, cond, TAU, R0)
    lo, hi = out["interval_censoring_bracket"]
    assert lo == pytest.approx(3_000 / 3_000) and hi == pytest.approx(10_000 / 1_000)
    assert lo <= out["estimate"] <= hi


def test_transfer_median_not_reached_is_reported_not_invented():
    out = E.transfer([_u(TAU, 0)] * 3, [_u(2_000)] * 3, TAU, R0)
    assert out["median_ratio"] is None and out["median_note"]


# ------------------------------------------------------------------------------------------------ bootstrap
def _paired_units(rng, n_rep=6, n_seed=4):
    ref, cond = [], []
    for r in range(n_rep):
        base = 10 ** rng.uniform(3.5, 4.7)                        # replicates differ a lot (world-set difficulty)
        for s in range(n_seed):
            ref.append((s, r, _u(base * (1 + 0.05 * rng.normal()))))
            cond.append((s, r, _u(base / 2 * (1 + 0.05 * rng.normal()))))
    return {"fresh": ref, "continual": cond}


def test_crossed_bootstrap_pairs_replicates_across_conditions():
    units = _paired_units(np.random.default_rng(0))

    def stat(d):
        return E.transfer(d["fresh"], d["continual"], TAU, R0)["estimate"]
    out = E.crossed_bootstrap(units, stat, "t/boot/1", n=400)
    assert out["estimate"] == pytest.approx(2.0, rel=0.05)
    lo, hi = out["ci95"]
    assert lo < 2.0 < hi and hi - lo < 0.6                        # paired by replicate: replicate variance cancels
    assert out["n_replicates"] == 6 and out["n_seeds"] == {"fresh": 4, "continual": 4}


def test_crossed_bootstrap_refuses_too_few_clusters():
    units = {"fresh": [(0, 0, _u(1000)), (1, 0, _u(1000))], "continual": [(0, 0, _u(500)), (1, 0, _u(500))]}
    out = E.crossed_bootstrap(units, lambda d: 1.0, "t/boot/2", n=50)
    assert out["ci95"] is None and "replicate" in out["interval_note"]
    units = {"fresh": [(0, 0, _u(1000)), (0, 1, _u(1000))], "continual": [(0, 0, _u(500)), (0, 1, _u(500))]}
    out = E.crossed_bootstrap(units, lambda d: 1.0, "t/boot/3", n=50)
    assert out["ci95"] is None and "seed" in out["interval_note"]


def test_crossed_bootstrap_is_deterministic():
    units = _paired_units(np.random.default_rng(1), 3, 3)

    def stat(d):
        return E.transfer(d["fresh"], d["continual"], TAU, R0)["estimate"]
    assert E.crossed_bootstrap(units, stat, "t/boot/4", n=200) == E.crossed_bootstrap(units, stat, "t/boot/4", n=200)


# ------------------------------------------------------------------------------------------------ retention
def test_retention_states():
    assert E.retention_state(True, False, True, True) == "acquired"            # the acquisition checkpoint
    assert E.retention_state(True, False, False, None) == "unacquired"
    assert E.retention_state(False, False, False, None) == "unmeasured"
    assert E.retention_state(True, True, False, True) == "acquired"            # retained
    assert E.retention_state(True, True, False, False) == "forgotten"
    assert E.retention_state(False, True, False, None) == "unmeasured"
    assert set(E.STATES) == {"unmeasured", "unacquired", "acquired", "forgotten"}


def test_change_classes():
    acq = _rates(0.6, 5)
    up = E.change_class(_rates(0.9, 6), acq, 0.6, "t/ch/1")
    assert up["class"] == "positive_backward_transfer" and up["delta"] > 0.2
    cat = E.change_class(_rates(0.05, 7), acq, 0.02, "t/ch/2")
    assert cat["class"] == "catastrophic_forgetting"
    part = E.change_class(_rates(0.35, 8), acq, 0.2, "t/ch/3")
    assert part["class"] == "partial_forgetting"
    same = E.change_class(_rates(0.6, 9), _rates(0.6, 10), 0.4, "t/ch/4")
    assert same["class"] == "within_variance" and same["ci95"][0] < 0 < same["ci95"][1]
    none = E.change_class(np.full(4, np.nan), np.zeros(4), None, "t/ch/5")
    assert none["class"] == "not_applicable"


def test_relative_retention():
    assert E.relative_retention(0.3, 0.6) == pytest.approx(0.5)
    assert E.relative_retention(0.3, 0.0) is None and E.relative_retention(None, 0.5) is None


def test_times_beyond_tau_are_the_observation_at_the_budget():
    # the checkpoint serving the budget target lies at the first chunk boundary >= B
    assert E.restricted_cost([_u(1_030)], 1_000) == pytest.approx(1_000.0)
    assert E.restricted_cost([_u(1_030, 0)], 1_000) == pytest.approx(1_000.0)
    assert E.restricted_cost([_u(500), _u(1_030, 0)], 1_000) == pytest.approx(750.0)
