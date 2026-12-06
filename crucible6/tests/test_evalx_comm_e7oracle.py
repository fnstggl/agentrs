"""E7/v2 oracles (evalx.comm.e7oracle) against the reference v3 transition: the independent sender->receiver line
of sight (M12) equals ref's and is asymmetric as documented; delivery and heard_count (M13) agree with ref on
generated v3 worlds; the two utterance-cost checks of V3-10 (local exactness with environment=False, full-dynamics
accounting) hold on real ticks; and every check reports injected faults."""
from collections import Counter

import numpy as np
import pytest

from crucible6 import gen, ref
from crucible6.config import M2Config
from crucible6.evalx.comm import e7oracle as O
from crucible6.gen import schema3
from crucible6.gen.schema3 import M3Config, SensorProfile, WorldConfigV3
from crucible6.ref.step3 import bresenham, inbox, step_v3


def envfree(cfg, p, s, a, u):
    return step_v3(cfg, p, s, a, utter=u, environment=False)


def real(cfg, p, s, a, u):
    return ref.step(cfg, p, s, a, utter=u)


def test_line_of_sight_matches_ref_and_is_asymmetric():
    asym = 0
    offsets = [(dy, dx) for dy in range(-6, 7) for dx in range(-6, 7) if (dy, dx) != (0, 0)]
    for dy, dx in offsets:
        a, b = (10, 10), (10 + dy, 10 + dx)
        assert O.line_cells(a, b) == bresenham(a, b)
        if max(abs(dy), abs(dx)) <= 5 and set(O.line_cells(a, b)) != set(O.line_cells(b, a)):
            asym += 1
    assert asym == 32                                              # M12: 32 of the 120 offsets within Chebyshev 5


CFGS = [
    WorldConfigV3(height=16, width=16, n_agents=6, n_symbols=4, m2=M2Config(), m3=M3Config(comm_range=4)),
    WorldConfigV3(height=16, width=16, n_agents=6, n_symbols=4, m2=M2Config(),
                  m3=M3Config(comm_range=6, bandwidth=3, profiles=(SensorProfile(), SensorProfile(radius=1)),
                              agent_profile=(0, 1, 0, 1, 0, 1))),
]


def _run(cfg, seed, ticks, fn):
    p = gen.generate(cfg, seed)
    s = gen.initial_state(cfg, p, seed)
    A, B = cfg.n_agents, schema3.bandwidth(cfg)
    r = np.random.default_rng(seed)
    hot = [schema3.a_transfer_e(cfg), schema3.a_transfer_m(cfg, 0), 1, 2, 3]
    for t in range(ticks):
        a = np.where(r.random(A) < 0.4, r.choice(hot, A), r.integers(0, schema3.n_actions(cfg), A)).astype(np.int32)
        u = np.where(r.random((A, B)) < 0.5, r.integers(1, cfg.n_symbols + 1, (A, B)), 0).astype(np.int32)
        fn(p, s, a, u)
        s, _ = ref.step(cfg, p, s, a, utter=u)
    return p


@pytest.mark.parametrize("ci", [0, 1])
def test_delivery_oracle_agrees_with_ref(ci):
    cfg = CFGS[ci]
    cov = Counter()

    def fn(p, s, a, u):
        s1, ev = ref.step(cfg, p, s, a, utter=u)
        rep = O.check_delivery(cfg, p, s1, ev, impl_inbox=inbox(cfg, p, s1))
        cov.update(rep)
    _run(cfg, 5 + ci, 80, fn)
    assert cov["inbox_mismatch_pairs"] == 0 and cov["heard_count_mismatch"] == 0, dict(cov)
    assert cov["delivered_pairs"] > 50 and cov["range_non_deliveries"] > 0
    if ci == 1:
        assert cov["hear_far_deliveries"] > 0


def test_utterance_cost_checks_hold_on_real_ticks():
    cfg = CFGS[0]
    kinds_a, kinds_b, causes = Counter(), Counter(), Counter()

    def fn(p, s, a, u):
        for i in np.flatnonzero((s["agent_alive"] == 1) & (u > 0).any(axis=1)):
            ra = O.cost_local(envfree, cfg, p, s, a, u, int(i))
            rb = O.cost_full(real, cfg, p, s, a, u, int(i))
            kinds_a[ra["kind"]] += 1
            kinds_b[rb["kind"]] += 1
            causes.update(rb["causes"])
            assert ra["kind"] != "fail", ra
            assert rb["kind"] != "fail", rb
    _run(cfg, 9, 60, fn)
    assert kinds_a["exact"] > 50 and kinds_b["exact"] + kinds_b["explained"] > 50


def test_checks_report_injected_faults():
    cfg = CFGS[0]
    p = gen.generate(cfg, 3)
    s = gen.initial_state(cfg, p, 3)
    A, B = cfg.n_agents, schema3.bandwidth(cfg)
    a = np.zeros(A, np.int32)
    u = np.full((A, B), 2, np.int32)
    s1, ev = ref.step(cfg, p, s, a, utter=u)
    ib = inbox(cfg, p, s1)
    r, _ = O.reach(cfg, p, s1)
    if r.any():
        bad = ib.copy()
        j, i = np.argwhere(r.T)[0]
        bad[j, i, 0] = 3                                           # a delivered symbol altered
        assert O.check_delivery(cfg, p, s1, ev, impl_inbox=bad)["inbox_mismatch_pairs"] == 1
    out = np.argwhere(~r.T & ~np.eye(A, dtype=bool))
    if len(out):
        bad = ib.copy()
        j, i = out[0]
        bad[j, i] = u[i]                                           # a message shown to a receiver out of reach
        assert O.check_delivery(cfg, p, s1, ev, impl_inbox=bad)["inbox_mismatch_pairs"] == 1
    ev2 = dict(ev, heard_count=np.asarray(ev["heard_count"]) + np.eye(A, dtype=np.int32)[0])
    assert O.check_delivery(cfg, p, s1, ev2, impl_inbox=ib)["heard_count_mismatch"] == 1

    def leaky_envfree(cfg_, p_, s_, a_, u_):                       # utterance heat also lands on a neighbour
        out_, e_ = envfree(cfg_, p_, s_, a_, u_)
        if np.asarray(u_)[0].any():
            out_ = dict(out_, cell_heat=out_["cell_heat"].copy())
            y, x = out_["agent_pos"][0]
            out_["cell_heat"][(y + 1) % cfg.height, x] += 1
        return out_, e_
    assert O.cost_local(leaky_envfree, cfg, p, s, a, u, 0)["kind"] == "fail"

    def far_matter(cfg_, p_, s_, a_, u_):                          # a matter change far from the speaker
        out_, e_ = real(cfg_, p_, s_, a_, u_)
        if np.asarray(u_)[0].any():
            out_ = dict(out_, cell_matter=out_["cell_matter"].copy())
            y, x = out_["agent_pos"][0]
            out_["cell_matter"][(y + 6) % cfg.height, (x + 6) % cfg.width, 0] += 1
        return out_, e_
    rb = O.cost_full(far_matter, cfg, p, s, a, u, 0)
    assert rb["kind"] == "fail" and any(k.startswith("conservation") or k == "cell_matter" for k in rb["unexplained"])


# ---------------------------------------------------------------------------------------------- C9 and C1(ii)
def test_c9_tolerance_one_ulp_passes_support_difference_fails():
    g = np.random.default_rng(0)
    grid = (g.random((4, 7, 7, 10)) * (g.random((4, 7, 7, 10)) < 0.3)).astype(np.float32)
    vec = (g.random((4, 30)) * (g.random((4, 30)) < 0.5)).astype(np.float32)
    ref_obs = {"grid": grid, "vec": vec}
    ulp = {"grid": grid.copy(), "vec": vec.copy()}
    nz = np.argwhere(grid != 0)[0]
    ulp["grid"][tuple(nz)] = np.nextafter(grid[tuple(nz)], np.float32(2.0))     # one ulp up (float32 log2 / division)
    r = O.compare_observations(ref_obs, ulp)
    assert r["pass"] and 0 < r["keys"]["grid"]["max_abs_diff"] <= O.C9_ATOL
    supp = {"grid": grid.copy(), "vec": vec.copy()}
    z = np.argwhere(vec == 0)[0]
    supp["vec"][tuple(z)] = np.float32(1e-9)                                     # tiny, but a new nonzero entry
    r = O.compare_observations(ref_obs, supp, names={"vec": [f"f{k}" for k in range(30)]})
    assert not r["pass"] and r["keys"]["vec"]["support_mismatches"] == 1 and r["keys"]["vec"]["max_abs_diff"] < 1e-6
    assert r["keys"]["vec"]["support_channels"] == [f"f{z[-1]}"]
    big = {"grid": grid.copy(), "vec": vec + np.float32(1e-3) * (vec != 0)}
    assert not O.compare_observations(ref_obs, big)["pass"]                     # same support, too far
    assert not O.compare_observations(ref_obs, {"grid": grid})["pass"]          # a missing key


def _msg_world(radius_rx: int, comm_range: int):
    profiles = (SensorProfile(), SensorProfile(radius=radius_rx))
    cfg = WorldConfigV3(height=16, width=16, n_agents=2, n_symbols=4, m2=M2Config(),
                        m3=M3Config(comm_range=comm_range, profiles=profiles, agent_profile=(0, 1)))
    p = gen.generate(cfg, 21)
    s = gen.initial_state(cfg, p, 21)
    s = {k: np.array(v, copy=True) for k, v in s.items()}
    s["cell_terrain"][:] = 0                                                     # no rock: no line-of-sight blocks
    s["agent_alive"][:] = 1
    s["agent_utter"][:] = 0
    return cfg, p, s


def test_m14_sensed_window_and_quadrant_placement():
    V, c = 7, 3
    # receiver 1 (radius 1) at (8, 8) facing E; sender 0 at (6, 10): ahead = +2, right = -2 (a tie -> ahead)
    cfg, p, s = _msg_world(radius_rx=1, comm_range=5)
    s["agent_pos"][:] = [(6, 10), (8, 8)]
    s["agent_dir"][:] = [0, 1]
    s["agent_utter"][0] = (3, 0)
    assert O.egocentric((8, 8), 1, (6, 10)) == (2, -2) and O.quadrant(2, -2) == 0
    msg, heard = O.expected_message_obs(cfg, p, s)
    assert O.hear_far_on(cfg) and not msg[1].any()                               # in V but beyond r_p = 1: not in grid
    assert heard[1, 0, 0, 2] == pytest.approx(1 / 3) and heard[1].sum() == pytest.approx(1 / 3)   # M14
    # the same receiver with the default radius senses the cell: grid at window (c - 2, c - 2), no summary entry
    cfg2, p2, s2 = _msg_world(radius_rx=3, comm_range=5)
    for k in ("agent_pos", "agent_dir", "agent_utter"):
        s2[k][:] = s[k]
    msg2, heard2 = O.expected_message_obs(cfg2, p2, s2)
    assert msg2[1, c - 2, c - 2, 0, 2] == 1.0 and msg2[1].sum() == 1.0 and heard2[1].sum() == 0
    # hear_far off (comm_range <= view // 2): a sender in reach but not sensed is not perceived at all
    cfg3, p3, s3 = _msg_world(radius_rx=1, comm_range=3)
    for k in ("agent_pos", "agent_dir", "agent_utter"):
        s3[k][:] = s[k]
    msg3, heard3 = O.expected_message_obs(cfg3, p3, s3)
    assert not O.hear_far_on(cfg3) and heard3 is None and not msg3[1].any()
    assert O.inbox(cfg3, p3, s3)[1, 0, 0] == 3                                   # heard (reach), just not perceived


def test_check_message_obs_counts_mismatches():
    cfg, p, s = _msg_world(radius_rx=3, comm_range=5)
    s["agent_pos"][:] = [(6, 10), (8, 8)]
    s["agent_dir"][:] = [0, 1]
    s["agent_utter"][0] = (3, 1)
    msg, heard = O.expected_message_obs(cfg, p, s)
    B, S = 2, 4
    gnames = ["unseen"] + [f"msg_{b}_{q}" for b in range(B) for q in range(S)]
    vnames = [f"heard_{q}_{b}_{t}" for q in O.QUADRANTS for b in range(B) for t in range(S)]
    grid = np.zeros((2, 7, 7, len(gnames)))
    for b in range(B):
        for q in range(S):
            grid[..., gnames.index(f"msg_{b}_{q}")] = msg[..., b, q]
    vec = np.zeros((2, len(vnames)))
    for qi, q in enumerate(O.QUADRANTS):
        for b in range(B):
            for t in range(S):
                vec[:, vnames.index(f"heard_{q}_{b}_{t}")] = heard[:, qi, b, t]
    assert O.check_message_obs(cfg, p, s, grid, vec, gnames, vnames)["mismatches"] == 0
    bad = grid.copy()
    bad[1, 1, 1, gnames.index("msg_0_2")] = 0.0                                  # the delivered symbol dropped
    bad[1, 0, 0, gnames.index("msg_1_3")] = 1.0                                  # a symbol at a wrong cell
    assert O.check_message_obs(cfg, p, s, bad, vec, gnames, vnames)["msg_cell_mismatches"] == 2
