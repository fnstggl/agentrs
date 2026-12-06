"""Golden tests for crucible6.evalx.stats (paired bootstrap, one-sided bootstrap p, Holm, Wilson, sign flip).

Values were checked against textbook results where one exists (Wilson 8/10 and 0/20, the Holm worked example, an
exactly enumerated sign-flip test) and are pinned otherwise; the paired bootstrap and Holm are also checked to equal
the preregistered L1 implementation in crucible6/scripts/l1_common.py bit for bit."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from crucible6.evalx import stats as S

D1 = np.array([0.5, -0.2, 1.3, 0.8, -0.1, 0.4, 0.9, 0.0, 1.1, 0.3])
D2 = np.array([-0.3, 0.1, -0.5, 0.2, -0.4, 0.05, -0.2, 0.0])


def test_paired_bootstrap_golden():
    r = S.paired_bootstrap(D1, n_resamples=2000, seed=0)
    assert r["mean"] == pytest.approx(0.5, abs=1e-12)
    assert r["ci95"] == pytest.approx([0.21, 0.80025], abs=1e-9)
    assert r["p_one_sided"] == pytest.approx(1 / 2001, abs=1e-15)     # no resampled mean <= 0
    r = S.paired_bootstrap(D2, n_resamples=2000, seed=3)
    assert r["mean"] == pytest.approx(-0.13125, abs=1e-12)
    assert r["ci"] == pytest.approx([-0.3, 0.0375], abs=1e-9)
    assert r["p_one_sided"] == pytest.approx(0.9340329835082459, abs=1e-12)
    assert r["n_units"] == 8 and r["n_resamples"] == 2000


def test_paired_bootstrap_degenerate_and_deterministic():
    r = S.paired_bootstrap(np.ones(7), n_resamples=500, seed=1)
    assert r["ci"] == [1.0, 1.0] and r["p_one_sided"] == pytest.approx(1 / 501)
    r = S.paired_bootstrap(-np.ones(7), n_resamples=500, seed=1)
    assert r["p_one_sided"] == pytest.approx(1.0)
    assert S.paired_bootstrap(D1, 300, 5) == S.paired_bootstrap(D1, 300, 5)
    assert S.one_sided_bootstrap_p(D1, 300, 5) == S.paired_bootstrap(D1, 300, 5)["p_one_sided"]


def test_nonfinite_policy_never_silent():
    with pytest.raises(S.NonFiniteError):
        S.paired_bootstrap([1.0, np.nan, 2.0])
    r = S.paired_bootstrap([1.0, np.nan, 2.0], n_resamples=100, on_nonfinite="drop")
    assert r["n_units"] == 2 and r["dropped"] == 1
    with pytest.raises(S.NonFiniteError):
        S.mean_ci([np.inf, 1.0])


def test_holm_textbook():
    assert S.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    out = S.holm_dict({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert out == {"d": (pytest.approx(0.02), True), "a": (pytest.approx(0.03), True),
                   "c": (pytest.approx(0.06), False), "b": (pytest.approx(0.06), False)}
    assert S.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    # step-down: once retained, later hypotheses are retained even if their adjusted p were < alpha
    out = S.holm_dict({"x": 0.001, "y": 0.04, "z": 0.0405}, alpha=0.05)
    assert out["x"][1] and not out["y"][1] and not out["z"][1]
    with pytest.raises(ValueError):
        S.holm([0.1, 1.5])


def test_wilson_textbook():
    r = S.proportion_ci(8, 10)
    assert (r["lo"], r["hi"]) == pytest.approx((0.4901624715, 0.9433178485), abs=1e-9)
    r = S.proportion_ci(0, 20)
    assert r["lo"] == 0.0 and r["hi"] == pytest.approx(1.959964 ** 2 / (20 + 1.959964 ** 2), abs=1e-6)
    r = S.proportion_ci(20, 20)
    assert r["hi"] == 1.0 and r["lo"] == pytest.approx(0.8388748419, abs=1e-9)
    assert S._z(0.95) == pytest.approx(1.959963985, abs=1e-8)


def test_sign_flip_exact():
    assert S.sign_flip_p([1, 2, 3, -1], alternative="greater") == pytest.approx(3 / 16)
    assert S.sign_flip_p([1, 2, 3, -1], alternative="two-sided") == pytest.approx(6 / 16)


def test_mean_ci_and_unpaired_golden():
    r = S.mean_ci([1, 2, 3, 4, 5], n_boot=1000, seed=0)
    assert r["mean"] == 3.0 and (r["lo"], r["hi"]) == pytest.approx((1.8, 4.2))
    r = S.unpaired_bootstrap([1, 1, 1, 0, 1], [0, 0, 1, 0, 0], n_resamples=2000, seed=6)
    assert r["mean_diff"] == pytest.approx(0.6) and r["ci"] == pytest.approx([0.0, 1.0])
    assert r["p_one_sided"] == pytest.approx(0.03698150924537731, abs=1e-12)


def _l1_common():
    p = Path(__file__).resolve().parents[1] / "scripts" / "l1_common.py"
    if not p.exists():
        return None
    spec = importlib.util.spec_from_file_location("l1_common_for_test", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_matches_preregistered_l1_procedure():
    C = _l1_common()
    if C is None:
        pytest.skip("scripts/l1_common.py not present")
    g = np.random.default_rng(42)
    for n in (5, 37, 128):
        d = g.normal(0.2, 1.0, n)
        a, b = S.paired_bootstrap(d, n_resamples=3000, seed=0), C.paired_bootstrap(d, n_resamples=3000, seed=0)
        assert a["mean"] == b["mean"] and a["ci95"] == b["ci95"] and a["p_one_sided"] == b["p_one_sided"]
    pv = {"m1_random": 0.003, "m1_frozen": 0.04, "m2_random": 0.012, "m2_frozen": 0.2}
    assert S.holm_dict(pv) == C.holm(pv)
