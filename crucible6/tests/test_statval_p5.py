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
