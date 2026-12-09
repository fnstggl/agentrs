"""WS-STAT round 3 (docs/STAT_PHASE3_CONTRASTS.md): the Phase 3 contrast decision transcribed from
PHASE3_PREREG_DRAFT revision 2, sections 1.4.2-1.4.4, its shared fixtures, and the simulation model."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from crucible6.evalx import l1a2
from crucible6.statval import p3_contrast as P

FIX_V2 = Path(__file__).parent / "data" / "statval_p3_contrast_fixtures_v2.json.gz"   # round 3 (bootstrap)
FIX = Path(__file__).parent / "data" / "statval_p3_contrast_fixtures.json.gz"         # v3: the final rule


def _y(case):
    return {t: {a: np.asarray(v, float) / case.get("scale", P.FIXTURE_SCALE) for a, v in arms.items()}
            for t, arms in case["y_counts"].items()}


def _compare(got: dict, exp: dict, tol=1e-9, p_tol=0.0):
    assert set(got) == set(exp)
    for k in exp:
        for f, v in exp[k].items():
            if isinstance(v, (bool, str)) or f in ("seeds_cam_above", "seeds_x_above"):
                assert got[k][f] == v, (k, f)
            elif f.startswith("p_") or f.endswith(":p_tost"):
                assert abs(got[k][f] - v) <= p_tol, (k, f, got[k][f], v)    # counts over B + 1
            else:
                assert abs(got[k][f] - v) <= tol, (k, f, got[k][f], v)


# ------------------------------------------------------------------------------------------------ definitions
def test_lambda_is_the_exact_normalised_log10_trapezoid():
    """The lead's lambda ruling: the definition governs (exact double-precision weights, not 4 decimals)."""
    g = np.log10([1e5, 3e5, 1e6, 3e6])
    w = np.diff(g)
    lam = np.zeros(4)
    lam[:-1] += w / 2
    lam[1:] += w / 2
    np.testing.assert_allclose(P.LAMBDA, lam / lam.sum(), rtol=0, atol=1e-15)
    assert [float(v) for v in P.LAMBDA] == [0.16150375373557727, 0.3384962462644227, 0.3384962462644227,
                                            0.16150375373557727]
    assert max(abs(a - b) for a, b in zip(P.LAMBDA, P.LAMBDA_PRINTED_R3)) < 4e-6
    assert P.load_fixtures(FIX_V2)["lambda"] == [repr(float(v)) for v in P.LAMBDA]


def test_p_values_as_drafted_with_the_tie_tolerance():
    q = np.asarray([-0.1, -0.05, 0.0, 0.05, 0.1])
    assert P.p_le(q, 0.0) == 4 / 6 and P.p_ge(q, 0.0) == 4 / 6              # (1 + #{q* <= c}) / (B + 1), inclusive
    assert P.p_le(q, -0.05) == 3 / 6 and P.p_ge(q, 0.05) == 3 / 6
    assert P.p_tost(q) == 3 / 6
    assert P.p_tost(np.zeros(99)) == 1 / 100
    t = np.asarray([1e-13, -1e-13, 2e-12, -2e-12])                           # the lead's ruling: tolerance 1e-12
    assert P.p_le(t, 0.0) == (1 + 3) / 5 and P.p_ge(t, 0.0) == (1 + 3) / 5
    assert P.p_le(np.asarray([-0.05 + 5e-13]), -0.05) == 1.0
    assert P.p_ge(np.asarray([0.05 - 5e-13]), 0.05) == 1.0
    assert P.p_ge(np.asarray([0.05 - 5e-12]), 0.05) == 0.5


def test_auc_is_correctly_rounded_and_order_independent():
    import itertools
    import math as m
    rs = np.random.default_rng(5)
    g = rs.integers(-8, 9, (5, 7, 4)) / 8
    a = P.auc(g)
    lam = [float(v) for v in P.LAMBDA]
    for perm in itertools.permutations(range(4)):
        b = np.asarray([[m.fsum(lam[k] * float(g[s, w, k]) for k in perm) for w in range(7)] for s in range(5)])
        np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(a, g @ P.LAMBDA, atol=1e-15)


def test_contrast_calls_the_draft_bootstrap_on_one_stream(monkeypatch):
    calls = []
    real = l1a2.hierarchical_replicates

    def spy(scores, n, stream):
        calls.append((sorted(scores), {a: np.asarray(v).copy() for a, v in scores.items()}, n, stream))
        return real(scores, 50, stream)

    monkeypatch.setattr(l1a2, "hierarchical_replicates", spy)
    rs = np.random.default_rng(1)
    yc, yx = rs.integers(0, 9, (5, 6, 5)) / 8, rs.integers(0, 9, (5, 6, 5)) / 8
    P.contrast_stats(yc, yx, "intake", "ppo", resamples=10_000)
    assert len(calls) == 5
    assert {c[3] for c in calls} == {"crucible6/G3-P3-A2-elementary-discovery-v1/contrast/v1/intake/cam-vs-ppo"}
    assert all(c[0] == ["cam", "x"] and c[2] == 10_000 for c in calls)
    gc, gx = yc[..., 1:] - yc[..., :1], yx[..., 1:] - yx[..., :1]
    np.testing.assert_array_equal(calls[0][1]["cam"], P.auc(gc))
    np.testing.assert_array_equal(calls[0][1]["x"], P.auc(gx))
    for k in range(4):
        np.testing.assert_array_equal(calls[k + 1][1]["cam"], gc[..., k])
        np.testing.assert_array_equal(calls[k + 1][1]["x"], gx[..., k])


def test_quantities_share_world_and_seed_draws():
    """A flat gain (equal at every checkpoint) gives the same replicate deltas for the AUC and every checkpoint,
    which holds only if the five calls share their draws (lambda sums to 1)."""
    rs = np.random.default_rng(2)
    base = rs.integers(0, 3, (5, 6, 1))                       # sevenths and W 6: no replicate exactly at +-0.05
    yc = np.concatenate([base, base + rs.integers(0, 4, (5, 6, 1)).repeat(4, axis=2)], axis=2) / 7
    yx = np.concatenate([base, base + 1 + np.zeros((5, 6, 4), int)], axis=2) / 7
    st = P.contrast_stats(yc, yx, "intake", "x", resamples=2000)
    for k in range(1, 5):
        assert st[f"k{k}:est"] == pytest.approx(st["auc:est"], abs=1e-12)
        assert st[f"k{k}:p_tost"] == st["auc:p_tost"]


def test_contrast_rejects_other_seed_counts():
    with pytest.raises(ValueError):
        P.contrast_stats(np.zeros((4, 8, 5)), np.zeros((4, 8, 5)), "intake", "x", resamples=10)
    with pytest.raises(ValueError):
        P.contrast_stats(np.zeros((5, 8, 4)), np.zeros((5, 8, 4)), "intake", "x", resamples=10)


def _stats(p_two=1.0, p_nd=1.0, lo=-1.0, hi=1.0, sc=5, sx=5, g=0.3, glo=0.1):
    s = {"p_two": p_two, "p_nd": p_nd, "ci95_lo": lo, "ci95_hi": hi, "seeds_cam_above": sc, "seeds_x_above": sx}
    for k in range(1, 5):
        s.update({f"k{k}:cam_g": g, f"k{k}:x_g": g, f"k{k}:cam_lo": glo, f"k{k}:x_lo": glo})
    return s


def test_floor_definition_is_strict_on_the_ci_and_inclusive_on_m_star():
    s = _stats(g=0.15, glo=0.0)
    assert not P.learns(s, "cam", 0.15)                                   # CI95 lo must be > 0
    s = _stats(g=0.15, glo=1e-9)
    assert P.learns(s, "cam", 0.15)                                       # G_hat >= m*
    assert not P.learns(s, "cam", 0.150001)
    s = _stats(g=0.0, glo=0.1)
    s["k4:cam_g"] = 0.2                                                   # one checkpoint suffices
    assert P.learns(s, "cam", 0.15)


def test_verdict_table():
    d = lambda st, m=0.15: P.decide_family({"intake/cam-vs-x": st}, m)["intake/cam-vs-x"]["verdict"]  # noqa: E731
    assert d(_stats(p_two=0.001, lo=0.1, hi=0.2), m=0.5) == "NOT_ANSWERED"      # floor overrides everything
    assert d(_stats(p_two=0.001, lo=0.1, hi=0.2)) == "FASTER"
    assert d(_stats(p_two=0.001, lo=0.1, hi=0.2, sc=3)) == "INCONCLUSIVE"       # 4 of 5 CAM seeds
    assert d(_stats(p_two=0.001, lo=0.0, hi=0.2)) == "INCONCLUSIVE"            # CI95 lo > 0, strict
    assert d(_stats(p_two=0.05, lo=0.1, hi=0.2)) == "INCONCLUSIVE"             # p < alpha, strict
    assert d(_stats(p_two=0.001, lo=-0.2, hi=-0.1)) == "SLOWER"
    assert d(_stats(p_two=0.001, lo=-0.2, hi=-0.1, sx=3)) == "INCONCLUSIVE"
    assert d(_stats(p_nd=0.01)) == "NO_DIFFERENT"
    assert d(_stats(p_nd=0.05)) == "INCONCLUSIVE"
    assert d(_stats(p_two=0.001, lo=0.01, hi=0.04, p_nd=0.001)) == "FASTER_WITHIN"
    assert d(_stats(p_two=0.001, lo=-0.04, hi=-0.01, p_nd=0.001)) == "SLOWER_WITHIN"
    st = _stats(p_nd=0.001, g=0.0, glo=0.0)
    st["k2:x_g"], st["k2:x_lo"] = 0.2, 0.01                                     # only the competitor learns
    assert d(st) == "NO_DIFFERENT"


def test_holm_within_the_family_separately_for_p_two_and_p_nd():
    fam = {"intake/cam-vs-a": _stats(p_two=0.02, lo=0.1, hi=0.2, p_nd=0.02),
           "intake/cam-vs-b": _stats(p_two=0.03, lo=0.1, hi=0.2, p_nd=0.5)}
    out = P.decide_family(fam, 0.15)
    assert out["intake/cam-vs-a"]["p_two_holm"] == pytest.approx(0.04)
    assert out["intake/cam-vs-b"]["p_two_holm"] == pytest.approx(0.04)
    assert out["intake/cam-vs-a"]["p_nd_holm"] == pytest.approx(0.04)
    assert out["intake/cam-vs-a"]["verdict"] == "FASTER_WITHIN"
    assert out["intake/cam-vs-b"]["verdict"] == "FASTER"
    fam["intake/cam-vs-c"] = _stats(p_two=0.04, lo=0.1, hi=0.2)
    out = P.decide_family(fam, 0.15)                                            # 3 x 0.02 = 0.06
    assert {v["verdict"] for v in out.values()} == {"INCONCLUSIVE"}


def test_m_star_per_type():
    fam = {"thermal/cam-vs-x": _stats(p_two=0.001, lo=0.1, hi=0.2, g=0.2),
           "mixing/cam-vs-x": _stats(p_two=0.001, lo=0.1, hi=0.2, g=0.2)}
    out = P.decide_family(fam, {"thermal": 0.15, "mixing": 0.3})
    assert out["thermal/cam-vs-x"]["verdict"] == "FASTER"
    assert out["mixing/cam-vs-x"]["verdict"] == "NOT_ANSWERED"


# ------------------------------------------------------------------------------------------------ fixtures
def test_fixtures_reproduce_exactly():
    fx = P.load_fixtures(FIX_V2)
    assert fx["api_version"] == P.API_VERSION_V2 and fx["resamples"] == P.B
    for case in fx["cases"]:
        got = P.evaluate_family_bootstrap_v2(_y(case), case["m_star"], resamples=fx["resamples"], suffix=fx["suffix"])
        _compare(got, case["expected"])


def test_fixtures_are_regenerated_identically():
    fx = P.load_fixtures(FIX_V2)
    new = P.make_fixtures_v2()
    assert [c["y_counts"] for c in new["cases"]] == [c["y_counts"] for c in fx["cases"]]


def test_fixtures_cover_every_verdict_and_the_decisive_cases():
    fx = P.load_fixtures(FIX_V2)
    seen = {v["verdict"] for c in fx["cases"] for v in c["expected"].values()}
    assert seen == set(P.VERDICTS)
    by = {c["name"]: c["expected"] for c in fx["cases"]}
    s = by["seed_rule"]["intake/cam-vs-ppo"]
    assert s["p_two_holm"] < 0.05 and s["ci95_lo"] > 0 and s["seeds_cam_above"] == 3
    assert s["verdict"] == "INCONCLUSIVE"
    for k, s in by["holm_decides"].items():
        assert s["p_two"] < 0.05 and s["p_two_holm"] >= 0.05 and s["ci95_lo"] > 0 and s["seeds_cam_above"] >= 4
        assert s["verdict"] == "INCONCLUSIVE"
    assert {v["verdict"] for v in by["late_only"].values()} == {"INCONCLUSIVE"}
    assert any(v["p_nd"] < 0.05 for v in by["floor"].values())         # the TOST passes, the floor overrides
    assert {v["verdict"] for v in by["floor"].values()} == {"NOT_ANSWERED"}


def test_tie_rule_makes_the_fixtures_independent_of_the_summation(monkeypatch):
    """Before the lead's tie ruling, a naive summation order moved exact AUC ties by one bit (up to 2 / (B + 1) on
    these fixtures). With the 1e-12 tolerance even naive orders reproduce every p-value exactly (the AUC lattice
    spacing, 1 / (80,000 S W), is far above 1e-12)."""
    fx = P.load_fixtures(FIX_V2)
    assert "fsum" in fx["tie_rule"]
    for order in ((3, 2, 1, 0), (0, 1, 2, 3)):
        monkeypatch.setattr(P, "auc", lambda g, o=order: sum(P.LAMBDA[k] * g[..., k] for k in o))
        for case in fx["cases"]:
            got = P.evaluate_family_bootstrap_v2(_y(case), case["m_star"], resamples=fx["resamples"])
            _compare(got, case["expected"])
    monkeypatch.setattr(P, "auc", lambda g: np.einsum("...k,k->...", g, P.LAMBDA))
    for case in fx["cases"]:
        _compare(P.evaluate_family_bootstrap_v2(_y(case), case["m_star"], resamples=fx["resamples"]), case["expected"])


# ------------------------------------------------------------------------------------------------ the model
class _Bank:
    def __init__(self, N=24, seed=0):
        rs = np.random.default_rng(seed)
        self.N = N
        self.O2 = (rs.random((N, 2, 4)) < rs.uniform(0.6, 1.0, (N, 1, 1))).astype(np.int8)
        self.R = (rs.random((N, 64, 2)) < rs.uniform(0.0, 0.1, (N, 1, 1))).astype(np.int8)
        self.o = self.O2.astype(float).mean((1, 2))
        self.r = self.R.astype(float).mean((1, 2))


@pytest.mark.parametrize("arm", [P.Arm("P2", math.inf), P.Arm("P2", 4.0), P.Arm("P1+L3:0.1", 4.0, 0.05, 4.0)])
def test_simulated_gains_match_the_profile(arm):
    b = _Bank()
    rng = np.random.default_rng(3)
    acc = np.zeros(4)
    n = 400
    for _ in range(n):
        idx = rng.choice(b.N, 16, replace=True)
        y = P.arm_levels(b, arm, idx, 5, 4, rng)
        acc += P.gains(y).mean((0, 1))
    np.testing.assert_allclose(acc / n, P.profile(arm.profile), atol=0.012)


def test_seed_competence_is_comonotone_and_initial_independent():
    rng = np.random.default_rng(4)
    comp = P._seed_comp(rng, np.asarray([0.05, 0.1, 0.2, 0.3, 0.4]), P.Arm("P2", 4.0, 0.05, 4.0), 5)
    order = np.argsort(comp[:, 1])
    for k in range(2, 5):
        np.testing.assert_array_equal(np.argsort(comp[:, k]), order)
    assert np.all(comp[:, 0] >= 0) and comp[:, 0].std() > 0


def test_profiles_truth_and_feasibility():
    np.testing.assert_allclose(P.profile("P1+L3:0.1"), [0, 0, 0.05, 0.2])
    np.testing.assert_allclose(P.profile("L2:0.1"), [0, 0, 0.1, 0.1])
    cell = P.CCell("t", "intake", P.Arm("P2+C:0.05"), (P.Arm("P2"),))
    tr = P.truth(cell)["x0"]
    assert tr["k"] == pytest.approx([0.05] * 4) and tr["auc"] == pytest.approx(0.05)
    b = _Bank()
    assert P.feasible(b, cell)[0]
    assert not P.feasible(b, P.CCell("t", "intake", P.Arm("C:2.0"), (P.Arm("F0"),)))[0]


def test_cell_grid_matches_the_prespecification():
    cs = P.cells()
    assert len(cs) == 8 + 12 + 8 + 16
    assert len({(c.type, c.name) for c in cs}) == len(cs)
    f1 = [c for c in cs if c.name in {f"a{i}" for i in range(1, 9)}]
    assert len(f1) == 8 and all(len(c.competitors) == 3 and c.type == "intake" for c in f1)
    assert all(c.W == 64 and c.S == 5 and c.E == 4 for c in cs)
    assert sum(c.n for c in cs) == 8 * 1000 + 12 * 1000 + 8 * 1000 + 16 * 500
    ext = P.extension(f1[0])
    assert ext.n == 3000 and ext.name == "a1+ext"


def test_dpower_cells_extend_round_two_A4():
    cs = P.dpower_cells("intake")
    assert [(c.name, c.W, c.k, c.n) for c in cs] == [
        ("A4W96_k2", 96, 2.0, 600), ("A4W96_k4", 96, 4.0, 600), ("A4W128_k2", 128, 2.0, 600),
        ("A4W128_k4", 128, 4.0, 600), ("A4W64_k5", 64, 5.0, 600), ("A4W64_k6", 64, 6.0, 600)]
    assert all(c.model == "M2" and c.kappa == 4.0 and c.S == 5 and c.Ec == 4 for c in cs)


# ------------------------------------------------------------------------------------------------ REV items
def _fh_blocks(tmp_path, verdicts: dict, lfc=None):
    """verdicts: type -> [families, K + 1] VERIFIED flags (column K = the confirmation)."""
    for t, v in verdicts.items():
        v = np.asarray(v)
        nf, kk = v.shape
        fam, cp = np.repeat(np.arange(nf), kk), np.tile(np.arange(kk), nf)
        d = tmp_path / "fh_family" / t
        d.mkdir(parents=True)
        lf = v if lfc is None else np.asarray(lfc[t])
        np.savez(d / "block_00.npz", family=fam.astype(float), checkpoint=cp.astype(float),
                 verdict=np.where(v.ravel(), 2.0, 0.0), **{"frozen:lfc": lf.ravel().astype(float)})


def test_fh_family_outcomes_apply_per_type_fresh_confirmation(tmp_path):
    from crucible6.statval import a2_fh
    types = ("intake", "mixing")
    v = {"intake": [[0, 1, 0, 1, 1],      # first VERIFIED at checkpoint 1, confirmed: a false confirmed claim
                    [1, 0, 0, 0, 0],      # VERIFIED, not confirmed
                    [0, 0, 0, 0, 1]],     # nothing VERIFIED: the confirmation is irrelevant
         "mixing": [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 1, 0, 1]]}
    _fh_blocks(tmp_path, v)
    r = a2_fh.outcomes(tmp_path, types)["full_rule"]
    assert r["base_per_arm"]["k"] == 3 and r["pertype_per_arm"]["k"] == 2
    assert r["first_verified_false_per_type"]["intake"]["k"] == 2
    assert r["per_claim"]["intake"]["k"] == 3 and r["per_claim"]["intake"]["n"] == 12
    assert r["pertype_six_arms_upper"] == pytest.approx(1 - (1 - 2 / 3) ** 6)


def test_extension_export_keeps_listed_files_and_appends(tmp_path):
    import hashlib
    from crucible6.statval import a2_report
    out, dest = tmp_path / "run", tmp_path / "ev"
    d = out / "eval" / "intake" / "FH-A_k4_E4+ext"
    d.mkdir(parents=True)
    for ch in range(2):
        np.savez(d / f"chunk_{ch:03d}.npz", meta=np.asarray('{"x": 0.1}'), i=np.arange(ch * 3, ch * 3 + 3.0),
                 verdict=np.zeros(3), **{"frozen:lfc": np.asarray([1.0, 0.0, np.nan])})
    dest.mkdir()
    (dest / "a.txt").write_text("kept")
    h = hashlib.sha256(b"kept").hexdigest()
    (dest / "SHA256SUMS").write_text(f"{h}  a.txt\n")
    r = a2_report.export_extensions(out, dest)
    assert r["cells"] == ["intake/FH-A_k4_E4+ext"] and r["n"]["intake/FH-A_k4_E4+ext"] == 6
    z = np.load(dest / "records_ext.npz")
    assert z["intake/FH-A_k4_E4+ext|frozen:lfc"].tolist() == [1, 0, -9] * 2
    lines = (dest / "SHA256SUMS").read_text().splitlines()
    assert lines[0] == f"{h}  a.txt" and lines[1].endswith("  records_ext.npz")
    first = (dest / "records_ext.npz").read_bytes()
    (dest / "SHA256SUMS").write_text(f"{h}  a.txt\n")
    a2_report.export_extensions(out, dest)
    assert (dest / "records_ext.npz").read_bytes() == first            # reproducible bytes
    (dest / "a.txt").write_text("changed")
    with pytest.raises(RuntimeError):
        a2_report.export_extensions(out, dest)


# ------------------------------------------------------------------------------------------------ report
def _fake_cols(n=40, nj=3, seed=6):
    rs = np.random.default_rng(seed)
    N = n * nj
    cols = {"i": np.repeat(np.arange(n), nj).astype(float), "j": np.tile(np.arange(nj), n).astype(float),
            "p_two": 2 * (1 + rs.integers(0, 5000, N)) / (P.B + 1), "p_nd": (1 + rs.integers(0, 10000, N)) / (P.B + 1),
            "ci95_lo": rs.normal(0, 0.05, N), "ci95_hi": rs.normal(0.05, 0.05, N),
            "seeds_cam_above": rs.integers(0, 6, N).astype(float), "seeds_x_above": rs.integers(0, 6, N).astype(float)}
    cols["p_two"] = np.minimum(cols["p_two"], 1.0)
    for k in range(1, 5):
        for a in ("cam", "x"):
            cols[f"k{k}:{a}_g"] = rs.integers(-200, 800, N) / 2560
            cols[f"k{k}:{a}_lo"] = rs.normal(0, 0.05, N)
    return cols


def test_compact_records_reproduce_every_verdict():
    from crucible6.statval import p3_report as R
    cols = _fake_cols()
    e = R.expand(R.compact(cols))
    for m in (None, 0.0, 0.15, 0.25):
        np.testing.assert_array_equal(R.verdicts(cols, m)["verdict"], R.verdicts(e, m)["verdict"])
    bad = dict(cols)
    bad["k1:cam_g"] = bad["k1:cam_g"] + 1e-4
    with pytest.raises(RuntimeError):
        R.compact(bad)


def test_without_floor_reading_bounds_the_floor_readings():
    from crucible6.statval import p3_report as R
    cols = _fake_cols(n=200)
    nf = R.verdicts(cols, None)
    for m in (0.0, 0.15, 0.3):
        v = R.verdicts(cols, m)
        assert not np.any(v["dir"] & ~nf["dir"]) and not np.any(v["eq"] & ~nf["eq"])


def test_m_star_interpolation(tmp_path, monkeypatch):
    from crucible6.statval import p3_report as R
    rates = {("intake", "A4_k1"): 0.01, ("intake", "A4_k2"): 0.2, ("intake", "A4_k4"): 0.6,
             ("intake", "A4W64_k5"): 0.9, ("intake", "A4W64_k6"): 0.95}

    def fake(out, t, name):
        r = rates.get((t, name))
        if r is None:
            return None, None
        n = 1000
        return None, {"verdict": np.where(np.arange(n) < round(r * n), 2.0, 0.0)}

    monkeypatch.setattr(R, "load_cell", fake)
    c = R.d3_power_curve(tmp_path, tmp_path)["intake"]
    assert c["m_star"] == pytest.approx(0.05 * (4 + (0.8 - 0.6) / 0.3))
    assert R.d3_power_curve(tmp_path, tmp_path)["thermal"]["m_star"] is None


def test_seed_level_permutation_and_welch():
    from crucible6.statval import p3_remedy as RM
    assert RM.SPLITS.shape == (252, 10) and np.all(RM.SPLITS.sum(1) == 5)
    r = RM.seed_tests(np.asarray([1.0, 1.1, 1.2, 1.3, 1.4]), np.asarray([0.0, 0.1, 0.2, 0.3, 0.4]))
    assert r["p_perm"] == pytest.approx(2 / 252) and r["d_obs"] == pytest.approx(1.0)
    r = RM.seed_tests(np.asarray([0.0, 0.1, 0.2, 0.3, 0.4]), np.asarray([0.0, 0.1, 0.2, 0.3, 0.4]))
    assert r["p_perm"] == 1.0 and r["p_welch"] == pytest.approx(1.0)
    from scipy import stats
    a, b = np.asarray([0.3, 0.1, 0.5, 0.2, 0.4]), np.asarray([0.1, 0.0, 0.2, 0.15, 0.05])
    assert RM.seed_tests(a, b)["p_welch"] == pytest.approx(stats.ttest_ind(a, b, equal_var=False).pvalue)


def test_post_hoc_remedy_rows_join_and_decide():
    from crucible6.statval import p3_report as R
    cols = _fake_cols(n=30, nj=3)
    cols["auc:est"] = np.linspace(-0.1, 0.1, len(cols["i"]))
    rm = {"i": cols["i"].copy(), "j": cols["j"].copy(), "auc_est": cols["auc:est"].copy(), "d_obs": cols["auc:est"],
          "p_perm": np.full(len(cols["i"]), 2 / 252), "p_welch": np.full(len(cols["i"]), 0.5)}
    for s in range(5):
        rm[f"a_cam_s{s}"] = np.full(len(cols["i"]), 0.1 * s)
        rm[f"a_x_s{s}"] = np.full(len(cols["i"]), 0.05 * s)
    dec = R.remedy_rows(cols, rm)
    assert set(dec) == set(R.REMEDY_VARIANTS)
    sign = np.sign(cols["auc:est"]).reshape(-1, 3)
    np.testing.assert_array_equal(dec["perm_no_seed_rule"], sign.astype(int))         # 3 x 2/252 < 0.05: all pass
    assert not dec["welch_no_seed_rule"].any()
    bad = dict(rm)
    bad["auc_est"] = rm["auc_est"] + 1e-15
    with pytest.raises(RuntimeError):
        R.remedy_rows(cols, bad)



# ------------------------------------------------------------------------------------------------ v3: the final rule
def _y3(case):
    return {t: {a: np.asarray(v, float) / P.FIXTURE_SCALE for a, v in arms.items()} for t, arms in case["y_counts"].items()}


def _compare_v3(got: dict, exp: dict, tol=1e-9):
    assert set(got) == set(exp)
    for k in exp:
        for f, v in exp[k].items():
            if isinstance(v, (bool, str)) or f in ("S",) or f.startswith("p_") or f.endswith(":p_tost"):
                assert got[k][f] == v, (k, f, got[k][f], v)
            else:
                assert abs(got[k][f] - v) <= tol, (k, f, got[k][f], v)


def test_v3_fixtures_reproduce_exactly_and_cover_every_verdict():
    fx = P.load_fixtures(FIX)
    assert fx["api_version"] == P.API_VERSION == "statval-p3-contrast/v3"
    seen = set()
    for case in fx["cases"]:
        got = P.evaluate_family(_y3(case), case["m_star"])
        _compare_v3(got, case["expected"])
        seen |= {v["verdict"] for v in got.values()}
    assert seen == set(P.VERDICTS)
    assert [c["y_counts"] for c in P.make_fixtures()["cases"]] == [c["y_counts"] for c in fx["cases"]]


def test_v3_holm_runs_over_the_whole_family_and_the_floor_overrides():
    fx = {c["name"]: c for c in P.load_fixtures(FIX)["cases"]}
    f2 = fx["f2_holm12"]["expected"]
    assert len(f2) == 12
    rejected = sorted(v["p_dir"] for v in f2.values() if v["verdict"] in ("FASTER", "SLOWER"))
    assert rejected and max(v["p_dir_holm"] for v in f2.values() if v["verdict"] == "FASTER") < 0.05
    smallest = min(f2.values(), key=lambda v: v["p_dir"])
    assert smallest["p_dir_holm"] == pytest.approx(min(1.0, 12 * smallest["p_dir"]))      # Holm over all 12
    fd = fx["floor_decides"]["expected"]["intake/cam-vs-ppo"]
    assert fd["p_dir_holm"] < 0.05 and fd["ci_lo"] > 0 and fd["floor"] and fd["verdict"] == "NOT_ANSWERED"
    s5 = fx["s5_generic"]["expected"]["intake/cam-vs-ppo"]
    assert s5["S"] == 5 and s5["p_dir"] == pytest.approx(2 / 252)


def test_v3_agrees_with_the_round_4_rule_module():
    from crucible6.statval import p4_rule as R4
    case = next(c for c in P.load_fixtures(FIX)["cases"] if c["name"] == "mixed_f1")
    y = _y3(case)["intake"]
    sv = {a: R4.seed_values(v) for a, v in y.items()}
    st = R4.contrast(sv["cam"], sv["ppo"])
    got = P.evaluate_family({"intake": y}, case["m_star"])["intake/cam-vs-ppo"]
    assert got["p_dir"] == st["p_dir"] and got["p_nd"] == st["p_nd"] and got["ci_lo"] == st["ci_lo"]
