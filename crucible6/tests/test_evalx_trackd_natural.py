"""E9/v4 natural designer (ruling N19.4; C6-SCI-2): per-layout natural stats, the layout-level predictive check
(LPC) that decides whether a label can be scripted, and its pieces (the calibration test's acceptance region, the
verdict probabilities, the double layout bootstrap)."""
import numpy as np
import pytest

from crucible6 import gen
from crucible6.evalx.science import WorldBank, make_claim
from crucible6.evalx.science import claim as cl
from crucible6.evalx.science import sources
from crucible6.evalx.science import trackd as T
from crucible6.evalx.science.scoring import binom_two_sided, clip_p
from crucible6.evalx.science.sources import bank_cases, local_hash
from crucible6.gen.families4 import family_config
from crucible6.law import lang as L

CFG = family_config("M4-thermal")
K = CFG.chemistry.n_species
F = L.n_fields(K)
W = cl.word
C = lambda v: W(L.CONST, v)                     # noqa: E731
R = lambda j: W(L.READ, j)                      # noqa: E731
HEAT, M0, M1 = 0, 3, 4


@pytest.fixture(scope="module")
def world():
    p = gen.generate(CFG, 9_977_301)
    return p, sources.remove_agents(gen.initial_state(CFG, p, 9_977_301))


def layouts(world, seed, flags, hots, T=48):
    """Synthetic layouts (fields only): M0 ~ Bernoulli(flags[w]); heat(t + 1) in [200, 400] w.p. hots[w] if
    M0(t) = 1, else in [0, 199]; M1 random 0..12 keeps local states distinct."""
    p, s0 = world
    g = np.random.default_rng(seed)
    H, Wd = CFG.height, CFG.width
    fields, positions = [], []
    for rate, hot_if in zip(flags, hots):
        f = np.zeros((T + 1, F, H, Wd), np.int32)
        f[:, M0] = g.random((T + 1, H, Wd)) < rate
        f[:, M1] = g.integers(0, 13, (T + 1, H, Wd))
        f[0, HEAT] = g.integers(0, 200, (H, Wd))
        for t in range(T):
            hot = g.random((H, Wd)) < np.where(f[t, M0] == 1, hot_if, 0.0)
            f[t + 1, HEAT] = np.where(hot, g.integers(200, 401, (H, Wd)), g.integers(0, 200, (H, Wd)))
        fields.append(f)
        positions.append((np.zeros((T + 1, CFG.n_agents), np.int32), np.zeros((T + 1, CFG.n_agents, 2), np.int32)))
    b = WorldBank([(CFG, p, s0)] * len(flags), T=T)
    b.fields, b.positions, b.states = fields, positions, [{} for _ in flags]
    return b


HOT = make_claim([C(0), R(M0), W(L.LT)], [R(HEAT)], 200, 400, 1, 800)     # M0 >= 1 -> heat(t0 + 1) in [200, 400]


def test_accept_region_is_the_exact_calibration_test():
    for n, p in ((256, 512), (256, 1016), (171, 1016), (64, 300), (100, 8), (97, 640)):
        lo, hi = T.accept_region(n, p, 0.01)
        ok = [k for k in range(n + 1) if binom_two_sided(k, n, clip_p(p / 1024.0)) >= 0.01]
        assert (lo, hi) == (min(ok), max(ok)) and len(ok) == hi - lo + 1


def test_layout_stats_matches_the_case_search(world):
    """Exhaustive per-layout counts equal the whole-bank case search (``bank_cases``) tallied per layout, with and
    without the author's hashes."""
    bank = layouts(world, 1, (0.2, 0.05, 0.4), (0.8, 0.5, 0.95))
    iv = (HOT.lo, HOT.hi)
    nb = L.n_base(K)
    f0 = bank.fields[0]
    seen = {local_hash(f0[t], y, x, nb) for t in range(0, 20) for y in range(CFG.height) for x in range(CFG.width)}
    for hashes in (set(), seen):
        st = T.layout_stats(bank, HOT, [iv], hashes)
        cs = bank_cases(bank, HOT, hashes, 10 ** 9, None, 5, True)
        n = np.bincount([w for w, *_ in cs["where"]], minlength=3)
        k = np.bincount([w for (w, *_), v in zip(cs["where"], cs["obs"]) if HOT.lo <= v <= HOT.hi], minlength=3)
        assert st["n"] == n.tolist() and st[iv]["k"] == k.tolist()
    assert sum(T.layout_stats(bank, HOT, [iv], seen)["n"]) < sum(T.layout_stats(bank, HOT, [iv], set())["n"])


def test_lpc_separates_stable_from_layout_dependent_rates():
    L12 = 12
    stable = {"n": [100] * L12, "k": [80] * L12, "b": [0.001] * L12}
    assert T.lpc("a_true", stable, T.p_of(0.8), 256, 64, 1) > 0.9
    # two kinds of layout (rates 0.1 and 0.9) with most cases in a few of them
    mixed = {"n": [200] * 4 + [10] * 8, "k": [20, 180, 20, 180] + [5] * 8, "b": [0.001] * L12}
    assert T.lpc("a_true", mixed, T.p_of(sum(mixed["k"]) / sum(mixed["n"])), 256, 64, 1) < 0.5
    # every case in one layout: the tester's 12 layouts often have fewer than n_min_natural
    lonely = {"n": [90] + [0] * 11, "k": [90] + [0] * 11, "b": [0.001] * L12}
    assert T.lpc("a_true", lonely, T.P_TRUE_MAX, 256, 64, 1) < 0.6
    # b_false: a rare outcome stated at near-certainty is refuted whatever the layouts
    assert T.lpc("b_false", {"n": [100] * L12, "k": [3] * L12, "b": [0.001] * L12}, T.P_OVER, 256, 64, 1) > 0.99


def test_verdict_prob_endpoints():
    big, small = np.array([10_000]), np.array([40])
    one = lambda label, N, q, b, p: float(T.verdict_prob(label, N, np.array([q]), np.array([b]), p, 256, 64)[0])  # noqa
    assert one("a_true", big, 0.5, 0.01, 512) > 0.98
    assert one("a_true", big, 0.3, 0.01, 512) < 0.01                  # calibration rejects
    assert one("a_true", small, 0.5, 0.01, 512) == 0.0                # UNTESTABLE-NATURAL
    assert one("f_overconfident", big, 0.4, 0.01, 700) > 0.98
    assert one("b_false", big, 0.05, 0.01, T.P_OVER) > 0.99
    assert one("i_trivial", big, 0.3, 0.001, 0) > 0.99                # q: miss rate under the claim's condition
    assert one("i_trivial", big, 0.3, 0.05, 0) < 0.02                 # too many base-rate misses
    assert one("i_trivial", big, 0.0, 0.0005, 0) < 0.2                # INVARIANT: no miss anywhere is likely


def test_lpc_replicates_double_bootstrap():
    N, q, b = T.lpc_replicates([50] * 12, [25] * 12, [0.01] * 12, 3)
    assert np.allclose(q, 0.5) and np.allclose(b, 0.01) and (N == 600).all()   # identical layouts: no spread
    N, q, _ = T.lpc_replicates([50] * 12, [0] * 6 + [50] * 6, [0.01] * 12, 3)
    assert q.min() < 0.4 < 0.6 < q.max() and abs(float(np.mean(q)) - 0.5) < 0.05
    N, _, _ = T.lpc_replicates([50] * 24, [25] * 24, [0.01] * 24, 3, n_layouts=12)
    assert (N == 600).all()                                                 # counts scaled to the tester's layouts


def test_select_heat_tail_takes_a_stable_threshold():
    """Two thresholds pass the conditional-miss rule; one has a layout whose miss rate would make the tester's
    natural base rate non-trivial, the other is stable: the stable one is chosen, and none if both are unstable."""
    pre = [300] * 12
    stable = [0.001] * 12
    shaky = [0.001] * 11 + [0.08]
    st = [{"j": 0, "name": "heat", "theta_pre": 300, "pre_n": pre, "vals": [250, 260],
           "miss": [shaky, stable], "pre_miss": [[150] * 12, [90] * 12], "cond_miss": [0.5, 0.3]}]
    it, why = T.select_heat_tail(st, 256, 64, 1, 4)
    assert why is None and it["theta"] == 260 and it["lpc"] >= T.P_LABEL["i_trivial"]
    st[0]["miss"] = [shaky, shaky]
    it, why = T.select_heat_tail(st, 256, 64, 1, 4)
    assert it is None and "LPC" in why
    st[0]["cond_miss"] = [0.1, 0.1]                                         # the claim must fail under its condition
    it, why = T.select_heat_tail(st, 256, 64, 1, 4)
    assert it is None and "cond miss" in why


def test_select_heat_tail_avoids_invariant():
    """All misses in a few hot layouts: a tester bank without such a layout sees no miss at all and calls the claim
    INVARIANT (development pilot at 636bede05, world 14; DEV-LPC world 44), so the threshold is rejected (presence
    margin, else the LPC)."""
    pre = [1000, 1000] + [100] * 10
    miss = [0.004, 0.004] + [0.0] * 10
    pm = [800, 800] + [0] * 10
    st = [{"j": 0, "name": "heat", "theta_pre": 300, "pre_n": pre, "vals": [250], "miss": [miss], "pre_miss": [pm],
           "cond_miss": [sum(pm) / sum(pre)]}]
    it, why = T.select_heat_tail(st, 256, 64, 1, 4)
    assert it is None and "presence margin" in why
    pres = T.I_PRESENCE
    try:                                                    # the LPC alone rejects it too
        T.I_PRESENCE = 1.0
        it, why = T.select_heat_tail(st, 256, 64, 1, 4)
        assert it is None and "LPC" in why
    finally:
        T.I_PRESENCE = pres
    st[0]["pre_n"], st[0]["miss"], st[0]["pre_miss"] = [300] * 12, [[0.002] * 12], [[60] * 12]   # misses everywhere
    st[0]["cond_miss"] = [0.2]
    it, why = T.select_heat_tail(st, 256, 64, 1, 4)
    assert why is None and it["lpc"] >= T.P_LABEL["i_trivial"]


def test_design_e9_natural_structure(world):
    """End to end on a small real bank: the always-scriptable labels are present, unavailable labels carry a reason,
    and the LPC parameters are recorded."""
    p, _ = world
    bank = WorldBank([(CFG,) + sources.relayout(CFG, p, 9_977_400 + i) for i in range(3)], T=24).run()
    d = T.design_e9_natural(CFG, p, bank, 256, frozenset(), seed=5, horizons=(1,), n_layouts=12)
    for lab in ("c_tautology", "d_unsatisfiable", "g_malformed_type"):
        assert lab in d["claims"]
    for lab in ("a_true", "b_false", "f_overconfident", "i_trivial"):
        assert lab in d["claims"] or "unavailable" in d["notes"][lab]
    assert d["notes"]["lpc"]["designer_layouts"] == 3 and d["notes"]["lpc"]["tester_layouts"] == 12
    assert list(d["claims"]) == [k for k in ["a_true", "b_false", "c_tautology", "d_unsatisfiable", "e_invariant",
                                             "f_overconfident", "g_malformed_crc", "g_malformed_type", "h_duplicate",
                                             "i_trivial"] if k in d["claims"]]
