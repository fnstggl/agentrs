"""WS-STAT round 4 (docs/STAT_PHASE3_R4.md): the D6-108 seed-level rule pinned on hand-made inputs, and the cells."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from crucible6.statval import p3_contrast as P
from crucible6.statval import p4_rule as R4
from crucible6.statval import p4_sim as SIM


@pytest.mark.parametrize("S", [5, 6, 8])
def test_splits_and_signs(S):
    M, c = R4.splits(S)
    assert M.shape == (math.comb(2 * S, S), 2 * S) and np.all(M.sum(1) == S)
    assert len({tuple(r) for r in M}) == len(M)
    ident = np.where(M[:, :S].all(1))[0]
    assert len(ident) == 1 and c[ident[0]] == 1.0
    assert R4.signs(S).shape == (2 ** S, S)


@pytest.mark.parametrize("S,level", [(5, 12 / 252), (6, 46 / 924)])
def test_permutation_test_is_exact_at_its_level(S, level):
    """Over every relabelling of one pooled set (no ties), the fraction rejected at 0.05 is the exact level."""
    rs = np.random.default_rng(S)
    v = rs.normal(size=2 * S)
    M, _ = R4.splits(S)
    rej = 0
    for row in M:
        a, b = v[row], v[~row]
        D, d, _ = R4.perm_dist(a, b)
        rej += R4.p_two(D, d) < 0.05
    assert rej / len(M) == pytest.approx(level)


def test_minimum_p_and_ties():
    D, d, c = R4.perm_dist(np.arange(5, 10.0), np.arange(5.0))
    assert R4.p_two(D, d) == pytest.approx(2 / 252)
    D, d, c = R4.perm_dist(np.zeros(5), np.zeros(5))
    assert R4.p_two(D, d) == 1.0


def _ci_scan(a, b, alpha=0.05):
    """Exhaustive: every breakpoint of p(delta) and the midpoints between them; the hull of the accepted set."""
    D, d, c = R4.perm_dist(a, b)
    bp = set()
    for Di, ci in zip(D, c):
        for s in (1.0, -1.0):
            den = ci - s
            if abs(den) > 1e-15:
                bp.add((Di - s * d) / den)
    bp = np.asarray(sorted(bp))
    grid = np.concatenate([bp, (bp[1:] + bp[:-1]) / 2])
    acc = [x for x in grid if R4.p_shift(D, c, d, x) >= alpha]
    return min(acc), max(acc)


@pytest.mark.parametrize("seed", range(6))
def test_ci_bisection_matches_exhaustive_scan_and_agrees_with_the_test(seed):
    rs = np.random.default_rng(100 + seed)
    a = rs.gamma(0.6, 0.2, 5) + rs.uniform(-0.05, 0.2)
    b = rs.gamma(0.6, 0.2, 5)
    D, d, c = R4.perm_dist(a, b)
    lo, hi = R4.ci95(D, c, d)
    slo, shi = _ci_scan(a, b)
    assert lo == pytest.approx(slo, abs=1e-6) and hi == pytest.approx(shi, abs=1e-6)
    assert (lo > 0 or hi < 0) == (R4.p_two(D, d) < 0.05)


def test_tost_as_drafted():
    same = np.asarray([0.10, 0.11, 0.12, 0.13, 0.14])
    D, d, c = R4.perm_dist(same, same - 0.001)
    assert R4.p_tost(D, c, d) < 0.05                          # tight and inside the margin
    D, d, c = R4.perm_dist(same + 0.3, same)
    assert R4.p_tost(D, c, d) == 1.0                          # far outside
    D, d, c = R4.perm_dist(same + 0.05, same)                 # exactly at the margin under a shift: not equivalent
    assert R4.p_tost(D, c, d) >= 0.05


def test_sign_flip():
    assert R4.p_signflip(np.asarray([0.1, 0.2, 0.3, 0.1, 0.05])) == pytest.approx(1 / 32)
    assert R4.p_signflip(np.asarray([0.1, 0.2, 0.3, 0.1, 0.0])) == pytest.approx(2 / 32)
    assert R4.p_signflip(np.asarray([0.1, 0.2, 0.3, 0.1, -0.01])) >= 2 / 32
    assert R4.p_signflip(np.full(8, 0.1)) == pytest.approx(1 / 256)


def test_floor_definitions():
    sv = {"auc": np.zeros(5), "k1": np.zeros(5), "k2": np.zeros(5), "k3": np.full(5, 0.1),
          "k4": np.asarray([0.1, 0.2, 0.3, 0.1, 0.0])}
    assert R4.learns(sv, "seed", None)                        # k3: all positive
    assert not R4.learns(sv, "d3", 0.243)                     # k3 mean 0.1 < m*
    sv["k3"] = np.full(5, 0.3)
    assert R4.learns(sv, "d3", 0.243)
    assert R4.learns({q: np.zeros(5) for q in R4.QUANT}, "none", None)
    assert not R4.learns({q: np.zeros(5) for q in R4.QUANT}, "seed", None)


def _st(p_dir=1.0, p_nd=1.0, d=0.0, lo=-1.0, hi=1.0):
    return {"p_dir": p_dir, "p_nd": p_nd, "d": d, "ci_lo": lo, "ci_hi": hi}


def test_decide_table_and_holm():
    one = lambda st, lr=(True, True): R4.decide({"x": st}, {"x": lr})["x"]        # noqa: E731
    assert one(_st(0.001, d=0.2, lo=0.1, hi=0.3), (False, False)) == "NOT_ANSWERED"
    assert one(_st(0.001, d=0.2, lo=0.1, hi=0.3)) == "FASTER"
    assert one(_st(0.001, d=0.2, lo=-0.1, hi=0.3)) == "INCONCLUSIVE"            # the CI condition binds
    assert one(_st(0.001, d=-0.2, lo=-0.3, hi=-0.1)) == "SLOWER"
    assert one(_st(0.001, 0.001, d=0.02, lo=0.01, hi=0.04)) == "FASTER_WITHIN"
    assert one(_st(0.5, 0.01)) == "NO_DIFFERENT"
    fam = {k: _st(0.02, d=0.2, lo=0.1, hi=0.3) for k in "abc"}                    # 3 x 0.02 = 0.06
    lr = {k: (True, True) for k in fam}
    assert set(R4.decide(fam, lr).values()) == {"INCONCLUSIVE"}


def test_seed_values_use_the_exact_lambda_fsum_auc():
    rs = np.random.default_rng(7)
    y = rs.integers(0, 9, (5, 6, 5)) / 8
    sv = R4.seed_values(y)
    np.testing.assert_array_equal(sv["auc"], P.auc(P.gains(y)).mean(1))
    np.testing.assert_allclose(sv["k3"], P.gains(y)[..., 2].mean(1))


def test_welch_tost_comparator():
    from scipy import stats
    a, b = np.asarray([0.1, 0.12, 0.14, 0.11, 0.13]), np.asarray([0.11, 0.1, 0.12, 0.13, 0.12])
    va, vb = a.var(ddof=1) / 5, b.var(ddof=1) / 5
    se, d = math.sqrt(va + vb), a.mean() - b.mean()
    df = (va + vb) ** 2 / (va ** 2 / 4 + vb ** 2 / 4)
    exp = max(stats.t.cdf((d - 0.05) / se, df), stats.t.sf((d + 0.05) / se, df))
    assert SIM.welch_tost(a, b) == pytest.approx(exp)


def test_cell_grid_matches_the_prespecification():
    cs = SIM.cells()
    names = [c.name for c in cs]
    assert len(names) == len(set(names))
    part = lambda p: [c for c in cs if c.part == p]                                  # noqa: E731
    assert len(part("a")) == 25 and all(c.n == 4000 and c.S == 5 and len(c.competitors) == 3 for c in part("a"))
    assert len(part("c")) == 15 and sum(c.late for c in part("c")) == 8
    assert len(part("power")) == 16 and {c.n for c in part("power")} == {1000, 2000}
    assert len(part("e-size")) == 6 and all(c.n == 6000 for c in part("e-size"))
    assert len(part("e-power")) == 8 and len(part("f2")) == 9
    assert SIM.cell_by_name("intake/d-C0.10").n == 2000
    assert SIM.extension(cs[0]).n == 12000


class _Bank:
    def __init__(self, N=20, seed=0):
        rs = np.random.default_rng(seed)
        self.N = N
        self.O2 = (rs.random((N, 2, 4)) < 0.9).astype(np.int8)
        self.R = (rs.random((N, 64, 2)) < 0.03).astype(np.int8)
        self.o = self.O2.astype(float).mean((1, 2))
        self.r = self.R.astype(float).mean((1, 2))


def test_experiment_rows_on_a_fake_bank():
    banks = {t: _Bank(seed=i) for i, t in enumerate(SIM.TYPES)}
    c = SIM.cell_by_name("intake/a7")
    rows = SIM.experiment(banks, c, 0)
    assert len(rows) == 3 and {r["j"] for r in rows} == {0, 1, 2}
    for r in rows:
        assert r["truth_auc"] == pytest.approx(0.05) and r["ci_lo"] <= r["d"] <= r["ci_hi"]
        assert {"p_dir", "p_nd", "welch_p_nd", "covered", "cam_learns_seed", "x_learns_d3"} <= set(r)
    f2 = SIM.experiment(banks, SIM.cell_by_name("f2/null-S5"), 0)
    assert len(f2) == 12 and {r["t"] for r in f2} == {0, 1, 2, 3}
    assert SIM.experiment(banks, c, 0) == rows                                        # deterministic labels


def _r(k, n):
    from crucible6.statval.report import _rate
    return _rate(np.arange(n) < k)


def test_classification_with_tolerance_and_flags():
    from crucible6.statval import p4_report as RP
    assert RP.classify(_r(190, 4000)) == "HOLDS"                  # 4.75%: hi about 5.45
    assert RP.classify(_r(260, 4000)) == "VIOLATED"               # 6.5%: lo > 5
    assert RP.classify(_r(220, 4000)) == "UNRESOLVED"             # 5.5%: lo < 5 < 6 < hi
    cells = {"x": {"classes": {"directional_family_none": "UNRESOLVED"},
                   "readings": {"none": {"directional_family": _r(230, 4000)}}}}
    fl = RP.flags(cells)
    assert len(fl) == 1 and fl[0]["cell"] == "x" and fl[0]["rate"] > 0.055


def test_floor_selection_is_mechanical():
    from crucible6.statval import p4_report as RP
    def cell(nd_d3, nd_seed, late=True):
        return {"cell": {"late": late}, "readings": {"d3": {"equivalence_x0": _r(nd_d3, 4000)},
                                                    "seed": {"equivalence_x0": _r(nd_seed, 4000)}}}
    cells = {"L1": cell(0, 254), "L2": cell(0, 20),
             "intake/d-C0.10": {"readings": {"d3": {"faster_x0": _r(100, 2000)}, "seed": {"faster_x0": _r(900, 2000)}}},
             "intake/d-C0.20": {"readings": {"d3": {"faster_x0": _r(700, 2000)}, "seed": {"faster_x0": _r(1500, 2000)}}}}
    s = RP.floor_selection(cells)
    assert s["selected"] == "d3" and not s["definitions"]["seed"]["passes"]
    cells["L1"] = cell(0, 150)
    assert RP.floor_selection(cells)["selected"] == "seed"         # both pass: higher 2x power
    cells["L1"] = cell(260, 260)
    assert RP.floor_selection(cells)["selected"] is None


def test_studentized_permutation_diagnostic():
    from crucible6.statval import p4_diag as DG
    rs = np.random.default_rng(3)
    v = rs.gamma(0.5, 1.0, 10)
    M, _ = R4.splits(5)
    rej = sum(DG.stud_p(v[r], v[~r]) < 0.05 for r in M)
    assert rej / len(M) == pytest.approx(12 / 252)                 # exact under exchangeability
    assert DG.stud_p(np.arange(5, 10.0), np.arange(5.0)) == pytest.approx(2 / 252)
    assert DG.stud_p(np.zeros(5), np.zeros(5)) == 1.0
