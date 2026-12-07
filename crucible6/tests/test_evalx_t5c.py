"""Ruling N19.5 (D6-58; C6-SCI-3): T5c, the tester's natural-mode test - episodes clustered by layout, CR2-type SE,
t(G_eff - 1) at nominal 0.002, INCONCLUSIVE below 16 episodes or G_eff 3 or above tau_hat 0.35."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from crucible6 import gen
from crucible6.evalx.science import ClaimLedger, Tester, WorldBank, encode_words, make_claim
from crucible6.evalx.science import claim as cl
from crucible6.evalx.science import sources
from crucible6.evalx.science import t5c as T5
from crucible6.evalx.science.sources import bank_cases, local_hash
from crucible6.evalx.science.tester import INCONCLUSIVE, LEARNING_LAYOUTS, NATURAL_TEST_STATUS, verdicts_digest
from crucible6.gen.families4 import family_config
from crucible6.law import lang as L

CFG = family_config("M4-thermal")
K = CFG.chemistry.n_species
F = L.n_fields(K)
W = cl.word
C = lambda v: W(L.CONST, v)                     # noqa: E731
R = lambda j: W(L.READ, j)                      # noqa: E731
HEAT, M0, M1 = 0, 3, 4
SIM = Path(__file__).resolve().parents[1] / "evidence" / "raw" / "C6-SCI-3-T5-sim-20261207" / "t5follow.py"


def _sim():
    spec = importlib.util.spec_from_file_location("t5follow", SIM)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------- the decision
CELLS = [(12, "ln0.5", 8, 0.5, 0.5), (12, "ln1", 1, 1.0, 0.9), (24, 0.3, 32, 0.5, 0.1), (6, 0.6, 128, 0.0, 0.5),
         (48, "ln1", 8, 1.0, 0.1), (4, "ln0.5", 1, 0.5, 0.9), (3, "ln1", 8, 0.0, 0.5)]


@pytest.mark.parametrize("cell", CELLS)
def test_t5c_reproduces_the_simulated_decisions(cell):
    """The implementation's decisions equal the simulation's (evidence/raw/C6-SCI-3-T5-sim-20261207/t5follow.py) on the
    same draws: abstention, calibration rejection, skill and direction, under the null and under false claims."""
    S = _sim()
    L_, share, r, tau, p0 = cell
    g = S.cell_rng(424242, cell)
    pt = S.pop_rate(p0, tau)
    for p in (min(max(pt, 1 / 1024), 1023 / 1024), 1016 / 1024, min(1016 / 1024, pt + 0.2)):
        for _ in range(60):
            n, e, eo = S.world(g, L_, share, r, tau, p0)
            st, cal, sk, below, _ = S.t5(e, eo, p, T5.TAU_MAX)
            got = T5.t5c(e, [int(o.sum()) for o in eo], p, S.B)
            if st == "INC":
                assert got["status"] == INCONCLUSIVE
            else:
                assert got["status"] == "OK"
                assert (got["calibration_rejects"], got["informative"], got["hits_below_p"]) == (cal, sk, below)


def test_t5c_size_spot_check():
    """A natural-bank-like null cell (12 layouts, lognormal sd 1, persistence 32, tau 0.5): calibration rejection,
    counting INCONCLUSIVE as non-rejection, stays at the simulated level (<= 1.5%; here with MC margin)."""
    S = _sim()
    g = np.random.default_rng(7)
    rej = 0
    for _ in range(600):
        n, e, eo = S.world(g, 12, "ln1", 32, 0.5, 0.5)
        r = T5.t5c(e, [int(o.sum()) for o in eo], S.pop_rate(0.5, 0.5), S.B)
        rej += r["status"] == "OK" and r["calibration_rejects"]
    assert rej / 600 <= 0.03


def test_t5c_inconclusive_rules():
    many = [40] * 12
    r = T5.t5c([3, 4, 5], [1, 2, 2], 0.5, 0.01)
    assert r["status"] == INCONCLUSIVE and r["reason"] == T5.REASON_EPISODES and r["episodes"] == 12
    r = T5.t5c([200, 5, 5], [100, 2, 3], 0.5, 0.01)                   # G_eff = 1.1
    assert r["status"] == INCONCLUSIVE and r["reason"] == T5.REASON_LAYOUTS and r["g_eff"] < T5.G_MIN
    r = T5.t5c(many, [4] * 6 + [36] * 6, 0.5, 0.01)                    # rates 0.1 and 0.9: tau_hat >> 0.35
    assert r["status"] == INCONCLUSIVE and r["reason"] == T5.REASON_HETEROGENEITY and r["tau_hat"] > T5.TAU_MAX
    r = T5.t5c(many, [20] * 12, 0.5, 0.01)                            # homogeneous and calibrated
    assert r["status"] == "OK" and r["tau_hat"] == 0.0 and not r["calibration_rejects"] and r["informative"]
    r = T5.t5c(many, [20] * 12, 0.9, 0.01)                            # q 0.5 claimed at 0.9
    assert r["status"] == "OK" and r["calibration_rejects"] and r["hits_below_p"]
    r = T5.t5c([40] * 12 + [0] * 3, [20] * 12 + [0] * 3, 0.5, 0.01)    # layouts without episodes are dropped
    assert r["layouts_with_episodes"] == 12 and abs(r["g_eff"] - 12) < 1e-9


def test_t5c_is_deterministic():
    a = T5.t5c([30, 25, 40, 22, 35], [10, 9, 15, 7, 12], 0.35, 0.05)
    assert a == T5.t5c([30, 25, 40, 22, 35], [10, 9, 15, 7, 12], 0.35, 0.05)


# ---------------------------------------------------------------------------------------------- episodes
@pytest.fixture(scope="module")
def world():
    p = gen.generate(CFG, 9_977_501)
    return p, sources.remove_agents(gen.initial_state(CFG, p, 9_977_501))


def bank(world, seed, n_worlds=6, T=48, persist=1, hot_if=0.8, flag=0.25):
    """Synthetic fields: M0 flags (held for ``persist`` ticks), heat(t + 1) hot w.p. hot_if where M0(t) = 1."""
    p, s0 = world
    g = np.random.default_rng(seed)
    H, Wd = CFG.height, CFG.width
    fields, positions = [], []
    for _ in range(n_worlds):
        f = np.zeros((T + 1, F, H, Wd), np.int32)
        blocks = g.random(((T + persist) // persist + 1, H, Wd)) < flag
        f[:, M0] = np.repeat(blocks, persist, axis=0)[:T + 1]
        f[:, M1] = g.integers(0, 13, (T + 1, H, Wd))
        for t in range(T):
            hot = g.random((H, Wd)) < np.where(f[t, M0] == 1, hot_if, 0.0)
            f[t + 1, HEAT] = np.where(hot, g.integers(200, 401, (H, Wd)), g.integers(0, 200, (H, Wd)))
        fields.append(f)
        positions.append((np.zeros((T + 1, CFG.n_agents), np.int32), np.zeros((T + 1, CFG.n_agents, 2), np.int32)))
    b = WorldBank([(CFG, p, s0)] * n_worlds, T=T)
    b.fields, b.positions, b.states = fields, positions, [{} for _ in range(n_worlds)]
    return b


HOT = make_claim([C(0), R(M0), W(L.LT)], [R(HEAT)], 200, 400, 1, 819)


def test_episodes_count_runs_once_and_match_the_case_search(world):
    b = bank(world, 1, n_worlds=3, persist=4)
    ep = T5.episodes(b, HOT)
    cs = bank_cases(b, HOT, set(), 10 ** 9, None, 3)
    per = np.bincount([w for w, *_ in cs["where"]], minlength=3)
    assert ep["cases"] == per.tolist()                                 # the same valid cases as the case search
    f = b.fields[0]
    v = f[:-1, M0] == 1
    starts = v.copy()
    starts[1:] &= ~v[:-1]
    assert ep["e"][0] == int(starts.sum()) < ep["cases"][0]             # persistent runs count once
    hit = (f[1:, HEAT] >= 200) & (f[1:, HEAT] <= 400)
    assert ep["k"][0] == int((starts & hit).sum())                      # each with its first case's outcome
    nb = L.n_base(K)
    seen = {local_hash(f[t], y, x, nb) for t in range(0, 10) for y in range(CFG.height) for x in range(CFG.width)}
    ef = T5.episodes(b, HOT, seen)
    csf = bank_cases(b, HOT, seen, 10 ** 9, None, 3)
    assert ef["cases"] == np.bincount([w for w, *_ in csf["where"]], minlength=3).tolist()
    assert ef["cases"][0] < ep["cases"][0]


# ---------------------------------------------------------------------------------------------- the tester
def one(t, c, hashes=frozenset()):
    led = ClaimLedger(K)
    led.add("a", 1, words=encode_words(c))
    led.freeze()
    return t.test(led, {"a": set(hashes)})


def test_tester_natural_verdicts_use_t5c_and_report_it(world):
    nat = bank(world, 2)
    rep = one(Tester(K, {"natural": nat}, mix={"natural": 256}, mode="natural", seed=1), HOT)
    r = rep["claims"][0]
    assert rep["natural_test_status"] == NATURAL_TEST_STATUS == "T5c (N19.5)"
    assert r["verdict"] == "SUPPORTED" and r["t5c"]["status"] == "OK", r
    for k in ("episodes", "g_eff", "tau_hat", "reason", "q", "se", "critical", "skill_lo"):
        assert k in r["t5c"]
    assert r["natural_scope"] == T5.SCOPE and r["verdict_by_source"]["natural"]["natural_scope"] == T5.SCOPE
    over = one(Tester(K, {"natural": nat}, mix={"natural": 256}, mode="natural", seed=1),
               make_claim(HOT.pre, HOT.obs, 200, 400, 1, 1010))["claims"][0]
    assert over["verdict"] == "OVERCONFIDENT", over
    few = bank(world, 3, n_worlds=2)                                   # G_eff <= 2: INCONCLUSIVE with its reason
    r2 = one(Tester(K, {"natural": few}, mix={"natural": 256}, mode="natural", seed=1), HOT)["claims"][0]
    assert r2["verdict"] == INCONCLUSIVE and r2["detail"] == T5.REASON_LAYOUTS and r2["t5c"]["g_eff"] < 3
    e9 = one(Tester(K, {"natural": nat}, mix={"natural": 256}, mode="e9", seed=1), HOT)["claims"][0]
    assert e9["verdict"] == "SUPPORTED" and "t5c" in e9                 # a natural-only e9 mix is a natural verdict


def test_tester_t5c_is_deterministic(world):
    nat = bank(world, 4)
    a = one(Tester(K, {"natural": nat}, mix={"natural": 256}, mode="natural", seed=9), HOT)
    b = one(Tester(K, {"natural": nat}, mix={"natural": 256}, mode="natural", seed=9), HOT)
    assert verdicts_digest(a) == verdicts_digest(b) and a["claims"][0]["t5c"] == b["claims"][0]["t5c"]


def test_learning_mode_uses_a_24_layout_bank_unless_declared(world):
    nat, shf = bank(world, 5, n_worlds=6), bank(world, 6, n_worlds=6)
    mix = {"natural": 128, "shifted": 128}
    with pytest.raises(ValueError, match="N19.5"):
        Tester(K, {"natural": nat, "shifted": shf}, mix=mix, mode="learning")
    t = Tester(K, {"natural": nat, "shifted": shf}, mix=mix, mode="learning", natural_layouts=6, seed=2)
    rep = one(t, HOT)
    r = rep["claims"][0]
    assert rep["natural_layouts"] == 6 and set(r["t5c_by_source"]) == {"natural", "shifted"}
    assert r["verdict"] == "SUPPORTED" and r["natural_scope"] == T5.SCOPE, r
    assert LEARNING_LAYOUTS == 24
