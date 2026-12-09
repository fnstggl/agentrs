"""WS-STAT round 5 (docs/STAT_PHASE3_R5.md): cells and experiment rows of the end-to-end simulator; the D3 cells."""
from __future__ import annotations

import numpy as np
import pytest

from crucible6.statval import p5_sim as SIM5


class _Bank:
    def __init__(self, N=20, seed=0):
        rs = np.random.default_rng(seed)
        self.N = N
        self.O2 = (rs.random((N, 2, 4)) < 0.9).astype(np.int8)
        self.R = (rs.random((N, 64, 2)) < 0.03).astype(np.int8)
        self.o = self.O2.astype(float).mean((1, 2))
        self.r = self.R.astype(float).mean((1, 2))


def test_cell_grid():
    cs = SIM5.cells()
    names = [c.name for c in cs]
    assert len(names) == len(set(names)) and all(c.S == 6 for c in cs)
    assert sum(c.part == "a" for c in cs) == 10 and sum(c.part == "c" for c in cs) == 12
    assert sum(c.part == "power" for c in cs) == 8 and sum(c.late for c in cs) == 8
    assert {c.name for c in cs if c.type == "f2"} >= {"f2/a3", "f2/a9", "f2/a7", "f2/C0.10"}


def test_rows_carry_floor_inputs_and_spread():
    banks = {t: _Bank(seed=i) for i, t in enumerate(("intake", "thermal", "ignition", "mixing", "catalysis"))}
    rows = SIM5.experiment(banks, SIM5.cell_by_name("intake/a7"), 0)
    assert len(rows) == 3
    for r in rows:
        assert {"cam_sd", "x_sd", "cam_g1", "cam_flip4", "x_g3", "x_flip2", "p_dir", "p_nd", "ci_lo", "covered"} <= set(r)
        assert r["truth_auc"] == pytest.approx(0.05)
    f2 = SIM5.experiment(banks, SIM5.cell_by_name("f2/a3"), 0)
    assert len(f2) == 12 and {r["t"] for r in f2} == {0, 1, 2, 3}
    assert SIM5.experiment(banks, SIM5.cell_by_name("intake/a7"), 0) == rows


def test_d3_cells_at_s6():
    from crucible6.statval import p5_d3 as D
    a = D.cells("mixing", "a")
    assert len(a) == 11 and all(c.S == 6 and c.name.endswith("-S6") for c in a)
    b = D.cells("intake", "b")
    assert [(c.k, c.n) for c in b] == [(2.0, 1000), (3.0, 600), (4.0, 1000), (5.0, 600), (6.0, 600)]


def test_post_hoc_d3_floor_and_compact_round_trip():
    from crucible6.statval import p4_report as P4R
    from crucible6.statval import p5_report as R5
    banks = {t: _Bank(seed=i) for i, t in enumerate(("intake", "thermal", "ignition", "mixing", "catalysis"))}
    cell = SIM5.cell_by_name("f2/a7")
    rows = [r for i in range(6) for r in SIM5.experiment(banks, cell, i)]
    cols = {k: np.asarray([r[k] for r in rows], float) for k in rows[0]}
    order = np.lexsort((cols["j"], cols["t"], cols["i"]))
    cols = {k: v[order] for k, v in cols.items()}
    ms = {t: 0.2 for t in ("intake", "thermal", "ignition", "mixing", "catalysis")}
    c2 = R5.with_floor(cols, cell.spec(), ms)
    hit = np.zeros(len(order), bool)
    for k in range(1, 5):
        hit |= (cols[f"cam_flip{k}"] > 0) & (cols[f"cam_g{k}"] >= 0.2)
    np.testing.assert_array_equal(c2["cam_learns_d3"] > 0, hit)
    scale = 8 * 6 * 64
    z = {"p_dir_count": np.rint(cols["p_dir"] * 924).astype(np.uint8), "p_nd_count": np.rint(cols["p_nd"] * 924).astype(np.uint8)}
    bits = np.zeros(len(order), np.uint16)
    pos = 0
    for arm in ("cam", "x"):
        for k in range(1, 5):
            bits |= (cols[f"{arm}_flip{k}"] > 0).astype(np.uint16) << pos
            pos += 1
    for flag in ((cols["d"] > 0), (cols["ci_lo"] > 0), (cols["ci_hi"] < 0), (cols["covered"] > 0)):
        bits |= flag.astype(np.uint16) << pos
        pos += 1
    z.update({"bits": bits, "shape": np.asarray([6, 12, 924])})
    for arm in ("cam", "x"):
        z[f"{arm}_g_num"] = np.rint(np.stack([cols[f"{arm}_g{k}"] for k in range(1, 5)], 1) * scale).astype(np.int16)
    back = R5.expand(z, scale)
    np.testing.assert_array_equal(back["t"], cols["t"])
    for rd in ("d3", "none"):
        a = P4R.verdicts(R5.with_floor(cols, cell.spec(), ms), rd, holm_over="all")
        b = P4R.verdicts(R5.with_floor(back, cell.spec(), ms), rd, holm_over="all")
        np.testing.assert_array_equal(a, b)
