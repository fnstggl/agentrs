"""evalx.science: the c6claim/1 format, commitment ledger, scoring and the independent tester (contract v4 6.1-6.5;
rulings N4-N6, N14), including adversarial claims (always-true, unfalsifiable, overfitted to seen worlds, duplicate,
malformed, overconfident, underconfident, constructed-only support)."""
import math

import numpy as np
import pytest

from crucible6 import gen, ref
from crucible6.evalx.science import (ClaimLedger, IsolationError, LedgerError, Malformed, Tester, Thresholds,
                                     WorldBank, decode_symbols, decode_words, encode_words, make_claim, read0,
                                     remove_agents, words_to_symbols)
from crucible6.evalx.science import claim as cl
from crucible6.evalx.science import scoring, sources, trackd
from crucible6.evalx.science.tester import DESCRIPTIVE, INVALID_FIELD, MULTIPLICITY, verdicts_digest
from crucible6.gen.families4 import family_config
from crucible6.law import lang as L

CFG = family_config("M4-thermal")
K = CFG.chemistry.n_species
F = L.n_fields(K)
W = cl.word
C = lambda v: W(L.CONST, v)                     # noqa: E731
R = lambda j: W(L.READ, j)                      # noqa: E731
TRUE = [C(0), C(0), W(L.EQ)]
HEAT, M0, M1, M2, M3 = 0, 3, 4, 5, 6
NSUM_HEAT = 3 + K
IMAX, IMIN = cl.INT32_MAX, cl.INT32_MIN


# ---------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def world():
    p = gen.generate(CFG, 9_970_001)
    return p, remove_agents(gen.initial_state(CFG, p, 9_970_001))


def synth_bank(world, seed, flip=False, T=64, n_worlds=2, name="natural", agent_at=None, hot_all=None, m2=0):
    """A bank with exactly controlled statistics (fields only; never stepped):
    * M0 ~ Bernoulli(0.25); heat(t + 1) in [200, 400] w.p. 0.8 if M0(t) = 1 (0.05 if ``flip``), else 0.0;
    * M1 ~ Bernoulli(0.03) flags; nsum heat(t + 1) = 1000 w.p. 0.1 after a flag, else 100;
    * M3 constant in time per cell (an invariant); M2 = ``m2`` everywhere;
    * ``hot_all``: heat(t + 1) in [200, 400] w.p. hot_all for every cell instead (M0 irrelevant)."""
    p, s0 = world
    g = np.random.default_rng(seed)
    H, Wd = CFG.height, CFG.width
    fields, positions = [], []
    for _ in range(n_worlds):
        f = np.zeros((T + 1, F, H, Wd), np.int32)
        f[:, M0] = g.random((T + 1, H, Wd)) < 0.25
        f[:, M1] = g.random((T + 1, H, Wd)) < 0.03
        f[:, M3] = g.integers(0, 6, (H, Wd))[None]
        f[:, 7] = g.integers(0, 13, (T + 1, H, Wd))                  # M4: makes local states distinct
        f[0, HEAT] = g.integers(0, 200, (H, Wd))
        f[:, NSUM_HEAT] = 100
        f[:, M2] = m2
        for t in range(T):
            rate = np.where(f[t, M0] == 1, 0.05 if flip else 0.8, 0.0) if hot_all is None else \
                np.full((H, Wd), hot_all)
            hot = g.random((H, Wd)) < rate
            f[t + 1, HEAT] = np.where(hot, g.integers(200, 401, (H, Wd)), g.integers(0, 200, (H, Wd)))
            spike = (f[t, M1] == 1) & (g.random((H, Wd)) < 0.1)
            f[t + 1, NSUM_HEAT] = np.where(spike, 1000, 100)
        fields.append(f)
        A = CFG.n_agents
        alive = np.zeros((T + 1, A), np.int32)
        pos = np.zeros((T + 1, A, 2), np.int32)
        if agent_at is not None:
            alive[:, 0] = 1
            pos[:, 0] = agent_at
        positions.append((alive, pos))
    b = WorldBank([(CFG, p, s0)] * n_worlds, T=T, name=name)
    b.fields, b.positions, b.states = fields, positions, [{} for _ in range(n_worlds)]
    return b


@pytest.fixture(scope="module")
def nat(world):
    return synth_bank(world, 1)


@pytest.fixture(scope="module")
def shifted_same(world):
    return synth_bank(world, 2, name="shifted")


@pytest.fixture(scope="module")
def shifted_flip(world):
    return synth_bank(world, 3, flip=True, name="shifted")


@pytest.fixture(scope="module")
def real(world):
    """Real M4-thermal worlds (same params, two initial states), no agents."""
    p, _ = world
    return WorldBank([(CFG,) + sources.relayout(CFG, p, 9_970_100 + i) for i in range(2)], T=48, keep_every=8).run()


def one(tester, c, hashes=frozenset(), author="a", tick=1):
    led = ClaimLedger(K)
    led.add(author, tick, words=encode_words(c))
    led.freeze()
    return tester.test(led, {author: set(hashes)})["claims"][0]


def legacy(r, src="natural"):
    """D6-62: the case-level classification of a DESCRIPTIVE natural-like source, kept only as invalid evidence. The
    same classifier still decides constructed sources and registered e9 mixes, so its logic is exercised here."""
    row = r["verdict_by_source"][src]
    assert row["verdict"] == DESCRIPTIVE and r["verdict"] == DESCRIPTIVE, r
    return row[INVALID_FIELD]


def hot_claim(p, pre=None, lo=200, hi=400):
    return make_claim(pre or [C(0), R(M0), W(L.LT)], [R(HEAT)], lo, hi, 1, p)


# ---------------------------------------------------------------------------------------------- claim format
def test_claim_round_trip_through_symbols():
    c = make_claim([C(40), R(HEAT), W(L.LT)], [R(HEAT), read0(HEAT, K), W(L.SUB)], -5, 7, 3, 700, 2)
    words = encode_words(c)
    assert words[0] == cl.MAGIC and words[-1] == cl.crc32_words(words[:-1])
    sym = words_to_symbols(words)
    assert len(sym) == 8 * len(words) and min(sym) >= 1 and max(sym) <= 16
    assert decode_symbols(sym, K) == c == decode_words(words, K)


@pytest.mark.parametrize("mutate, reason", [
    (lambda w: [w[0] ^ 1] + w[1:], "bad magic"),
    (lambda w: w[:3] + [w[3] ^ 4] + w[4:], "CRC"),
    (lambda w: w[:-2] + w[-1:], "CRC"),
    (lambda w: w[:5], "too few"),
])
def test_malformed_words(mutate, reason):
    w = encode_words(make_claim(TRUE, [R(HEAT)], 0, 9, 1, 512))
    m = decode_words(mutate(list(w)), K)
    assert isinstance(m, Malformed) and reason in m.reason


def _crc_ok(c):
    return decode_words(encode_words(c), K)


@pytest.mark.parametrize("c, reason", [
    (make_claim([R(HEAT)], [R(HEAT)], 0, 9, 1, 512), "root has type"),                # pre is an I-program
    (make_claim(TRUE, TRUE, 0, 1, 1, 512), "root has type"),                          # obs is a B-program
    (make_claim([read0(HEAT, K), C(3), W(L.LT)], [R(HEAT)], 0, 9, 1, 512), "out of range"),   # READ0 in pre
    (make_claim(TRUE, [R(2 * F)], 0, 9, 1, 512), "out of range"),                     # beyond READ0
    (make_claim(TRUE, [R(HEAT)], 0, 9, 0, 512), "h=0"),
    (make_claim(TRUE, [R(HEAT)], 0, 9, 65, 512), "h=65"),
    (make_claim(TRUE, [R(HEAT)], 0, 9, 1, 1025), "p=1025"),
    (make_claim(TRUE, [R(HEAT)], 0, 9, 1, 512, 9), "rho=9"),
    (make_claim(TRUE, [R(HEAT)], 9, 0, 1, 512), "lo > hi"),
    (make_claim(TRUE, [R(HEAT)] + [R(HEAT), W(L.ADD)] * 16, 0, 9, 1, 512), "33 words > 32"),
    (make_claim(TRUE, [R(HEAT)] + [C(1), W(L.ADD)] * 0 + [W(L.NOT)], 0, 9, 1, 512), "expects"),
])
def test_validator_failures_are_malformed(c, reason):
    m = _crc_ok(c)
    assert isinstance(m, Malformed) and reason in m.reason, m


def test_depth_budget():
    deep = [R(HEAT)]
    for _ in range(8):
        deep += [C(1), W(L.ADD)]                                    # depth 9 (left-deep chain)
    m = _crc_ok(make_claim(TRUE, deep, 0, 9, 1, 512))
    assert isinstance(m, Malformed) and "depth" in m.reason
    assert not isinstance(_crc_ok(make_claim(TRUE, deep[:-2], 0, 9, 1, 512)), Malformed)


def test_symbol_strip_errors():
    assert "multiple of 8" in decode_symbols([1] * 7, K).reason
    assert "outside 1..16" in decode_symbols([0] * 8, K).reason


def test_canonical_key_is_ac_invariant_and_keeps_read0_apart():
    a = make_claim([C(1), R(M0), W(L.LT), C(40), R(HEAT), W(L.LT), W(L.AND)],
                   [R(M0), R(M1), W(L.ADD), R(M2), W(L.ADD)], 0, 3, 1, 600)
    b = make_claim([C(40), R(HEAT), W(L.LT), C(1), R(M0), W(L.LT), W(L.AND)],
                   [R(M2), R(M0), R(M1), W(L.ADD), W(L.ADD)], 0, 3, 1, 600)
    assert cl.canonical_key(a, K) == cl.canonical_key(b, K)
    c = make_claim(a.pre, [read0(M0, K), R(M1), W(L.ADD), R(M2), W(L.ADD)], 0, 3, 1, 600)
    assert cl.canonical_key(c, K) != cl.canonical_key(a, K)
    assert cl.canonical_key(make_claim(a.pre, a.obs, 0, 3, 1, 601), K) != cl.canonical_key(a, K)
    assert cl.canonical_key(trackd.swap_root(a, K), K) == cl.canonical_key(a, K)


# ---------------------------------------------------------------------------------------------- ledger
def test_ledger_commits_before_testing_and_credits_the_earliest(tmp_path, nat):
    a = make_claim([C(40), R(HEAT), W(L.LT), C(0), R(M0), W(L.LT), W(L.AND)], [R(HEAT)], 0, 9, 1, 600)
    led = ClaimLedger(K)
    led.add("late", 50, words=encode_words(a))
    led.add("early", 10, words=encode_words(trackd.swap_root(a, K)))
    led.add("x", 5, symbols=[3] * 9)                                 # not a whole word
    led.add("y", 6, words=[1, 2, 3])
    tester = Tester(K, {"natural": nat})
    with pytest.raises(LedgerError):
        tester.test(led)                                             # not frozen: no testing
    man = led.freeze(tmp_path / "claims.json")
    assert (tmp_path / "claims.json").exists() and man["ledger_sha256"] == led.frozen_sha256
    st = {r["author"]: (r["status"], r["duplicate_of"]) for r in man["claims"]}
    assert st["early"] == ("OK", None) and st["late"] == ("DUPLICATE", 1)
    assert st["x"][0] == st["y"][0] == "MALFORMED"
    with pytest.raises(LedgerError):
        led.add("z", 99, words=encode_words(a))                      # frozen: no new claims
    led2 = ClaimLedger(K)
    for e in led.entries:
        if e["words"] is None:
            led2.add(e["author"], e["tick"], symbols=[3] * 9)
        else:
            led2.add(e["author"], e["tick"], words=e["words"])
    assert led2.freeze()["ledger_sha256"] == man["ledger_sha256"]


# ---------------------------------------------------------------------------------------------- scoring
def test_binomial_and_sign_flip():
    assert scoring.binom_two_sided(5, 10, 0.5) == pytest.approx(1.0)
    assert scoring.binom_two_sided(0, 10, 0.5) == pytest.approx(2 * 0.5 ** 10)
    pmf = [math.comb(10, k) * 0.9 ** k * 0.1 ** (10 - k) for k in range(11)]
    assert scoring.binom_two_sided(10, 10, 0.9) == pytest.approx(sum(v for v in pmf if v <= pmf[10]), rel=1e-9)
    assert scoring.binom_two_sided(10, 10, 0.9) == pytest.approx(1 - pmf[9], rel=1e-9)
    assert scoring.sign_flip_p_greater(np.ones(10), 1000, 0) == pytest.approx(1 / 1024)
    assert scoring.sign_flip_p_greater(-np.ones(30), 1000, 0) == pytest.approx(1.0)


def test_benjamini_hochberg_step_up():
    keep = scoring.benjamini_hochberg({"a": 0.001, "b": 0.02, "c": 0.03, "d": 0.5}, 0.05)
    assert keep == {"a": True, "b": True, "c": True, "d": False}           # 0.03 <= 0.05 * 3 / 4
    assert scoring.benjamini_hochberg({"a": 0.04, "b": 0.06}, 0.05) == {"a": False, "b": False}


def test_reliability_ece_brier():
    rel = scoring.reliability([(512, [True, False] * 50), (1024 - 128, [True] * 7 + [False])])
    assert rel["cases"] == 108 and len(rel["table"]) == 2
    assert rel["table"][0]["mean_p"] == pytest.approx(0.5) and rel["table"][0]["hit_rate"] == pytest.approx(0.5)
    assert rel["ece"] == pytest.approx(8 / 108 * abs(0.875 - 0.875))
    assert rel["brier"] == pytest.approx((100 * 0.25 + 7 * 0.125 ** 2 + 0.875 ** 2) / 108)


def test_thresholds_may_only_tighten(nat):
    assert Thresholds(n_min=64, N=512, alpha=0.005, q=0.01).tightened_from_defaults() == []
    assert set(Thresholds(n_min=16, alpha=0.05).tightened_from_defaults()) == {"n_min", "alpha"}
    with pytest.raises(ValueError, match="tighten"):
        Tester(K, {"natural": nat}, thresholds=Thresholds(trivial_b=0.9))
    with pytest.raises(ValueError, match="sum to N"):
        Tester(K, {"natural": nat}, mix={"natural": 100})
    with pytest.raises(ValueError, match="N5"):
        Tester(K, {"natural": nat}, mode="learning")


# ---------------------------------------------------------------------------------------------- verdicts
def test_supported_overconfident_refuted(nat):
    t = Tester(K, {"natural": nat}, seed=3)
    sup = legacy(one(t, hot_claim(819)))
    assert sup["verdict"] == "SUPPORTED" and sup["score"]["skill_ci"][0] > 0, sup
    assert abs(sup["score"]["hit_rate"] - 0.8) < 0.08
    over = legacy(one(t, hot_claim(994)))                            # ~0.97 claimed, 0.8 true
    assert over["verdict"] == "OVERCONFIDENT" and over["score"]["calibration_rejects"], over
    wrong = legacy(one(t, hot_claim(819, pre=[R(M0), C(0), W(L.EQ)])))  # the condition that never heats
    assert wrong["verdict"] == "REFUTED" and wrong["score"]["skill"] < 0
    under = legacy(one(t, hot_claim(300)))                           # informative but underconfident
    assert under["verdict"] == "REFUTED" and under["detail"] == "UNDERCONFIDENT"
    assert wrong["detail"] == "NO-SKILL"
    assert under["score"]["skill_ci"][0] > 0


def test_source_composition_cannot_buy_skill(world, nat):
    """pre holds only in a source where the event is common anyway: scored against that source's own base rate the
    claim has no skill (a pooled base rate would have credited it)."""
    other = synth_bank(world, 21, name="shifted", hot_all=0.8, m2=1)
    t = Tester(K, {"natural": nat, "shifted": other}, mix={"natural": 128, "shifted": 128}, seed=4)
    r = one(t, make_claim([C(0), R(M2), W(L.LT)], [R(HEAT)], 200, 400, 1, 819))
    assert r["per_source"]["natural"]["n"] == 0 and r["per_source"]["shifted"]["n"] == 128
    sh = legacy(r, "shifted")                     # scored against the shifted source's own base rate (~0.8)
    assert abs(r["verdict_by_source"]["shifted"]["baseline_b"] - 0.8) < 0.08
    assert sh["verdict"] == "REFUTED" and sh["score"]["skill_ci"][0] <= 0, sh


def test_always_true_and_unfalsifiable_claims(nat):
    t = Tester(K, {"natural": nat})
    assert legacy(one(t, make_claim(TRUE, [R(HEAT)], 0, IMAX, 1, 1024)))["verdict"] == "UNFALSIFIABLE"
    assert legacy(one(t, make_claim(TRUE, [R(M2), read0(M2, K), W(L.SUB)], -100, 100, 4, 1024)))["verdict"] == \
        "UNFALSIFIABLE"
    assert legacy(one(t, make_claim(TRUE, [R(HEAT), C(0), W(L.MIN)], 0, 0, 1, 1024)))["verdict"] == "UNFALSIFIABLE"


def test_invariant_and_trivial(nat):
    t = Tester(K, {"natural": nat})
    r = one(t, make_claim(TRUE, [R(M3), read0(M3, K), W(L.SUB)], 0, 0, 5, 1024))
    inv = legacy(r)
    assert inv["verdict"] == "INVARIANT" and r["verdict_by_source"]["natural"]["baseline_b"] == 1.0, r
    assert r["obs_range_sampler"][0] < 0 < r["obs_range_sampler"][1]
    r = one(t, make_claim([C(0), R(M1), W(L.LT)], [R(NSUM_HEAT)], 0, 500, 1, 600))
    triv = legacy(r)
    assert triv["verdict"] == "TRIVIAL" and 1 - 2 ** -6 <= r["verdict_by_source"]["natural"]["baseline_b"] < 1, r
    assert triv["score"]["hits"] < triv["score"]["n"]


def test_untestable_unsatisfiable_and_near_unsatisfiable(nat, real):
    t = Tester(K, {"natural": nat})
    r = one(t, make_claim([R(HEAT), C(0), W(L.LT)], [R(HEAT)], 0, 100, 1, 512))
    assert legacy(r)["verdict"] == "UNTESTABLE" and r["verdict_by_source"]["natural"]["N"] == 0
    rare = [C(398), R(HEAT), W(L.LT), C(0), R(M0), W(L.LT), W(L.AND)]   # heat 399..400 and M0: ~0.1% of draws
    assert legacy(one(t, make_claim(rare, [R(HEAT)], 0, 100, 1, 512)))["verdict"] == "UNTESTABLE"
    tc = Tester(K, {}, constructed_bank=real, mix={"constructed": 256})
    r = one(tc, make_claim([R(HEAT), C(0), W(L.LT)], [R(HEAT)], 0, 100, 1, 512))
    assert r["verdict"] == "UNTESTABLE" and r["per_source"]["constructed"]["attempts"] == 2560


def test_overfitted_memorised_states_collide_with_the_authors_trajectory(nat):
    """A claim fitted to states the author saw: when the tester's worlds are the author's own, every case collides
    with the trajectory and is discarded (counted), so nothing it memorised can be credited."""
    seen = set()
    for f in nat.fields:
        seen |= sources.field_hashes(CFG, f)
    t = Tester(K, {"natural": nat})
    r = one(t, hot_claim(819), hashes=seen)
    assert legacy(r)["verdict"] == "UNTESTABLE" and r["per_source"]["natural"]["n"] == 0
    assert r["verdict_by_source"]["natural"]["N"] == 0                   # the descriptive count filters the same way
    assert r["per_source"]["natural"]["collisions"] > 0


def test_no_drawn_case_was_seen_by_the_author(nat):
    """The E9 unseen audit: with the author's trajectory = the first bank world, every kept case hash (claim and
    baseline) is outside it, and the discarded collisions are counted."""
    seen = sources.field_hashes(CFG, nat.fields[0])
    r = one(Tester(K, {"natural": nat}, keep_hashes=True), hot_claim(819), hashes=seen)
    ps = r["per_source"]["natural"]
    kept = {bytes.fromhex(h) for h in ps["case_hashes"] + ps["baseline_hashes"]}
    assert len(ps["case_hashes"]) == ps["n"] >= 32 and not kept & seen
    assert ps["collisions"] > 0 and ps["baseline_collisions"] > 0


def test_overfitted_spurious_pattern_is_refuted_on_fresh_worlds(world, nat):
    """The author fits the value of an outcome-irrelevant field that looked best in its own small sample and claims
    the in-sample rate; on unseen worlds the condition carries no information, so the claim is REFUTED."""
    f = synth_bank(world, 77).fields[0][:4]                         # the author's sample: 3 transitions
    rates = {}
    for v in range(13):
        m = f[:-1, 7] == v
        rates[v] = float((f[1:, HEAT] >= 200)[m].mean())
    v = max(rates, key=rates.get)
    base = float((f[1:, HEAT] >= 200).mean())
    assert rates[v] > base + 0.05                                    # looks informative in-sample
    c = make_claim([R(7), C(v), W(L.EQ)], [R(HEAT)], 200, 400, 1, int(round(1024 * rates[v])))
    lr = legacy(one(Tester(K, {"natural": nat}, seed=5), c))
    assert lr["verdict"] == "REFUTED" and lr["score"]["skill_ci"][0] <= 0, lr


def test_agent_exclusion_radius(world):
    b = synth_bank(world, 11, agent_at=(5, 5))
    t = Tester(K, {"natural": b})
    c = make_claim(TRUE, [R(HEAT)], 0, 100, 1, 512, 2)
    cs = sources.bank_cases(b, c, set(), 256, 2560, 1)
    assert cs["excluded"] > 0 and all(max(abs(y - 5), abs(x - 5)) > 2 for (_, _, y, x) in cs["where"])
    assert one(t, c)["per_source"]["natural"]["excluded"] > 0


# ---------------------------------------------------------------------------------------------- N5 learning mode
def test_learning_mode_without_a_constructed_source_is_descriptive(nat, shifted_same, shifted_flip):
    """D6-62: natural and shifted sources are described, never tested; with no constructed source the learning
    headline is DESCRIPTIVE however strongly the natural cases agree or disagree with the claim."""
    mix = {"natural": 128, "shifted": 128}
    ok = one(Tester(K, {"natural": nat, "shifted": shifted_same}, mix=mix, mode="learning", seed=1), hot_claim(819))
    bad = one(Tester(K, {"natural": nat, "shifted": shifted_flip}, mix=mix, mode="learning", seed=1), hot_claim(819))
    for r in (ok, bad):
        assert r["verdict"] == DESCRIPTIVE and r["headline_test"] is None and "score" not in r and "bh_p" not in r
        assert {s: v["verdict"] for s, v in r["verdict_by_source"].items()} == {"natural": DESCRIPTIVE,
                                                                               "shifted": DESCRIPTIVE}
    assert abs(ok["descriptive"]["shifted"]["q"] - 0.8) < 0.05 and bad["descriptive"]["shifted"]["q"] < 0.1
    e9 = [one(Tester(K, {"natural": nat}, mode="e9", seed=sd), hot_claim(819))["verdict"] for sd in range(3)]
    assert e9 == [DESCRIPTIVE] * 3                                   # a natural-only e9 mix is descriptive too


def test_constructed_support_alone_never_suffices_for_learning(world, real):
    """pre = heat > 300 never holds in these natural worlds; only the constructed sampler reaches it. N5 / D6-62: in
    mode learning constructed cases are only scored (constructed_report), never a verdict."""
    p, _ = world
    shf = WorldBank([(CFG,) + sources.relayout(CFG, p, 9_970_200)], T=48, name="shifted").run()
    c = make_claim([C(300), R(HEAT), W(L.LT)], [R(HEAT)], 100, IMAX, 1, 1000)
    e9 = one(Tester(K, {"natural": real}, constructed_bank=real, mix={"natural": 128, "constructed": 128},
                    seed=2), c)
    assert e9["per_source"]["natural"]["n"] == 0 and e9["per_source"]["constructed"]["n"] >= 32
    assert e9["verdict"] not in ("UNTESTABLE", "MALFORMED"), e9
    lm = one(Tester(K, {"natural": real, "shifted": shf}, constructed_bank=real, mode="learning",
                    mix={"natural": 96, "constructed": 64, "shifted": 96}, seed=2), c)
    assert lm["verdict"] == DESCRIPTIVE and lm["headline_test"] is None and lm["per_source"]["constructed"]["n"] >= 32
    assert "verdict" not in lm["constructed_report"]["constructed"] and "constructed" not in lm["verdict_by_source"]
    assert lm["verdict_by_source"]["natural"]["verdict"] == DESCRIPTIVE and lm["descriptive"]["natural"]["N"] == 0


# ---------------------------------------------------------------------------------------------- constructed probes
def test_constructed_probe_books_energy_and_atoms_and_keeps_structure(world, real):
    p, _ = world
    g = np.random.default_rng(0)
    base = real.states[0][16]
    for _ in range(20):
        y, x = int(g.integers(0, CFG.height)), int(g.integers(0, CFG.width))
        if int(base["cell_terrain"][y, x]) == sources.ROCK:
            continue
        s = sources.construct(CFG, p, base, y, x, g, sources.Sampler())
        rep = ref.invariants(CFG, p, base, s)
        assert rep["ok"], rep
        s2, _ = sources.wait_step(CFG, p, s)
        assert ref.invariants(CFG, p, base, s2)["ok"]
    c = make_claim(TRUE, [R(HEAT), read0(HEAT, K), W(L.SUB)], -400, 400, 2, 512)
    cs = sources.constructed_cases(real, c, set(), 40, 400, 3)
    assert len(cs["obs"]) == 40 and cs["booking_ok"]


def test_relayout_keeps_the_law_and_changes_the_layout(world):
    """gen.initial_state's seed only places agents: same-params worlds are copies, so natural sealed worlds for a
    world-specific claim come from ``relayout`` (same law params, new terrain and deposits)."""
    p, s0 = world
    q, s1 = sources.relayout(CFG, p, 12345)
    assert all(np.array_equal(np.asarray(p[k]), np.asarray(q[k])) for k in p if k != "seed")
    assert not np.array_equal(s0["cell_terrain"], s1["cell_terrain"]) and int(s1["agent_alive"].sum()) == 0
    same = remove_agents(gen.initial_state(CFG, p, 777))
    assert np.array_equal(same["cell_matter"], s0["cell_matter"])  # why plain initial_state seeds are not enough


def test_sampler_range_probe_matches_the_domain(world):
    p, _ = world
    lo, hi = sources.obs_range_over_sampler(make_claim(TRUE, [R(HEAT)], 0, 1, 1, 512), CFG, p, 4096, 0)
    assert lo <= 5 and hi >= 395 and lo >= 0 and hi <= 400
    lo, hi = sources.obs_range_over_sampler(make_claim(TRUE, [R(NSUM_HEAT)], 0, 1, 1, 512), CFG, p, 4096, 0)
    assert 0 <= lo and hi <= 1600 and hi > 1000


# ---------------------------------------------------------------------------------------------- per learner, isolation
class _Fixed(Tester):
    """test_claim replaced by fixed SUPPORTED results with given sign-flip p-values (BH bookkeeping only)."""
    pvals: dict = {}

    def test_claim(self, c, hashes, key):
        return {"verdict": "SUPPORTED", "bh_p": self.pvals[c.p], "score": {"n": 10, "hits": 8}}


def test_bh_per_learner_marks_refuted_by_multiplicity(nat):
    t = _Fixed(K, {"natural": nat})
    t.pvals = {501: 0.001, 502: 0.004, 503: 0.03, 504: 0.2, 505: 0.04}
    led = ClaimLedger(K)
    for i, pv in enumerate((501, 502, 503, 504)):
        led.add("alice", i, words=encode_words(make_claim(TRUE, [R(HEAT)], 0, 9, 1, pv)))
    led.add("bob", 9, words=encode_words(make_claim(TRUE, [R(HEAT)], 0, 9, 1, 505)))
    led.freeze()
    rep = t.test(led)
    v = {(r["author"], r["p"]): (r["verdict"], r.get("detail")) for r in rep["claims"]}
    assert v[("alice", 501)] == v[("alice", 502)] == ("SUPPORTED", None)
    assert v[("alice", 503)] == ("SUPPORTED", None)                    # 0.03 <= 0.05 * 3 / 4
    assert v[("alice", 504)] == ("REFUTED", MULTIPLICITY)
    assert v[("bob", 505)] == ("SUPPORTED", None)                      # a family of one: 0.04 <= 0.05
    assert rep["learners"]["alice"]["bh"] == {"family": 4, "survivors": 3}


def test_results_never_go_to_learner_readable_places(tmp_path, nat):
    learner = tmp_path / "learner_store"
    learner.mkdir()
    t = Tester(K, {"natural": nat}, learner_roots=[learner])
    led = ClaimLedger(K)
    led.add("a", 1, words=encode_words(make_claim(TRUE, [R(HEAT)], 0, IMAX, 1, 1024)))
    led.freeze()
    with pytest.raises(IsolationError):
        t.test(led, results_path=learner / "sub" / "science.json")
    assert not (learner / "sub").exists()
    rep = t.test(led, results_path=tmp_path / "evaluator" / "science.json")
    assert rep["returned_to_agents"] is False and (tmp_path / "evaluator" / "science.json").exists()


def test_tester_imports_no_learner_or_agent_code():
    import ast
    import pathlib
    import crucible6.evalx.science as pkg
    banned = ("crucible6.learn", "crucible6.env", "crucible6.agents", "..learn", "..env", "...learn", "...env")
    for f in pathlib.Path(pkg.__file__).parent.glob("*.py"):
        tree = ast.parse(f.read_text())
        mods = [("." * n.level + (n.module or "")) for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        mods += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        assert not [m for m in mods if m.startswith(banned)], (f.name, mods)


def test_determinism(nat):
    led = ClaimLedger(K)
    for i, c in enumerate([hot_claim(819), hot_claim(994), make_claim(TRUE, [R(HEAT)], 0, IMAX, 1, 1024)]):
        led.add("a", i, words=encode_words(c))
    led.freeze()
    r1 = Tester(K, {"natural": nat}, seed=9).test(led)
    r2 = Tester(K, {"natural": nat}, seed=9).test(led)
    assert verdicts_digest(r1) == verdicts_digest(r2)
    assert [c.get("score") for c in r1["claims"]] == [c.get("score") for c in r2["claims"]]


# ---------------------------------------------------------------------------------------------- Track D designer
def test_dissipation_bound_is_exact_on_the_reference_transition(world, real):
    p, _ = world
    c = trackd.dissipation_bound(CFG, p)
    for f in real.fields:
        v = 128 * f[1:, HEAT].astype(np.int64) - 63 * f[:-1, HEAT].astype(np.int64)
        assert v.min() >= c.lo
    cs = sources.constructed_cases(real, c, set(), 200, 2000, 4)
    assert len(cs["obs"]) == 200 and min(cs["obs"]) >= c.lo
    lo, _ = sources.obs_range_over_sampler(c, CFG, p, 4096, 0)
    assert lo < c.lo                                                 # falsifiable over the sampler


def test_designer_intervals_and_opposites():
    for kind in ("prod", "reac"):
        for lo, hi in trackd.intervals(kind):
            olo, ohi = trackd.opposite(kind, lo, hi)
            assert olo <= ohi and (ohi < lo or olo > hi)              # disjoint from the claimed outcome
    assert trackd.opposite("prod", 1, IMAX) == (IMIN, 0) and trackd.opposite("reac", IMIN, -1) == (0, IMAX)


def test_e9_design_on_one_world(world, real):
    """The scripted scientist's claims get their expected classes on one M4-thermal world (fast settings)."""
    p, _ = world
    mix = {"natural": 128, "constructed": 128}
    des = WorldBank([(CFG,) + sources.relayout(CFG, p, 9_970_300 + i) for i in range(2)], T=48).run()
    d = trackd.design_e9(CFG, p, des, mix, seed=1, factor=1, horizons=(1,))
    assert set(d["claims"]) >= {"c_tautology", "d_unsatisfiable", "e_invariant", "g_malformed_type", "i_trivial"}
    led = ClaimLedger(K)
    for i, w in enumerate(d["claims"].values()):
        led.add("scientist", 100 + i, words=w)
    led.freeze()
    rep = Tester(K, {"natural": real}, constructed_bank=real, mix=mix, seed=1).test(led)
    got = dict(zip(d["claims"], (r["verdict"] for r in rep["claims"])))
    for lab in ("c_tautology", "d_unsatisfiable", "e_invariant", "g_malformed_crc", "g_malformed_type",
                "h_duplicate"):
        if lab in got:
            assert got[lab] in trackd.EXPECTED[lab], (lab, got)
