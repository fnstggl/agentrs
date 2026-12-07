"""C6-SCI-2 (D6-45): natural coverage of the claim tester. Per-source verdicts, a natural headline with a minimum
natural n (UNTESTABLE-NATURAL below it) and a whole-bank natural budget, declared constructed regimes reported per
regime, source disagreements and unseen-filter sensitivity as findings."""
import numpy as np
import pytest

from crucible6 import gen
from crucible6.evalx.science import ClaimLedger, Tester, Thresholds, WorldBank, encode_words, make_claim
from crucible6.evalx.science import claim as cl
from crucible6.evalx.science import sources
from crucible6.evalx.science.sources import SAMPLERS, Sampler, local_hash, relayout
from crucible6.evalx.science.tester import DESCRIPTIVE, INVALID_FIELD, UNTESTABLE_NATURAL
from crucible6.gen.families4 import family_config
from crucible6.law import lang as L

CFG = family_config("M4-thermal")
K = CFG.chemistry.n_species
F = L.n_fields(K)
W = cl.word
C = lambda v: W(L.CONST, v)                     # noqa: E731
R = lambda j: W(L.READ, j)                      # noqa: E731
HEAT, M0, M1 = 0, 3, 4
NB = 3 + K


@pytest.fixture(scope="module")
def world():
    p = gen.generate(CFG, 9_977_001)
    return p, sources.remove_agents(gen.initial_state(CFG, p, 9_977_001))


def synth(world, seed, rate_flag=0.25, hot_if=0.8, T=64, n_worlds=2, name="natural"):
    """Fields only: M0 ~ Bernoulli(rate_flag); heat(t + 1) in [200, 400] w.p. hot_if if M0(t) = 1, else in [0, 199];
    M1 random 0..12 makes local states distinct."""
    p, s0 = world
    g = np.random.default_rng(seed)
    H, Wd = CFG.height, CFG.width
    fields, positions = [], []
    for _ in range(n_worlds):
        f = np.zeros((T + 1, F, H, Wd), np.int32)
        f[:, M0] = g.random((T + 1, H, Wd)) < rate_flag
        f[:, M1] = g.integers(0, 13, (T + 1, H, Wd))
        f[0, HEAT] = g.integers(0, 200, (H, Wd))
        for t in range(T):
            hot = g.random((H, Wd)) < np.where(f[t, M0] == 1, hot_if, 0.0)
            f[t + 1, HEAT] = np.where(hot, g.integers(200, 401, (H, Wd)), g.integers(0, 200, (H, Wd)))
        fields.append(f)
        positions.append((np.zeros((T + 1, CFG.n_agents), np.int32), np.zeros((T + 1, CFG.n_agents, 2), np.int32)))
    b = WorldBank([(CFG, p, s0)] * n_worlds, T=T, name=name)
    b.fields, b.positions, b.states = fields, positions, [{} for _ in range(n_worlds)]
    return b


@pytest.fixture(scope="module")
def real(world):
    p, _ = world
    return WorldBank([(CFG,) + relayout(CFG, p, 9_977_100 + i) for i in range(2)], T=48, keep_every=8).run()


def one(tester, c, hashes=frozenset()):
    led = ClaimLedger(K)
    led.add("a", 1, words=encode_words(c))
    led.freeze()
    return tester.test(led, {"a": set(hashes)})["claims"][0]


HOT = make_claim([C(0), R(M0), W(L.LT)], [R(HEAT)], 200, 400, 1, 819)


def test_natural_headline_and_per_source_disagreement(world, real):
    """Natural cases support the claim; in the constructed regime (random heat) the same claim has no skill: the
    headline is the natural verdict and the disagreement is a finding, not an average."""
    nat = synth(world, 1)
    t = Tester(K, {"natural": nat}, constructed_bank=real, mix={"natural": 128, "constructed": 128}, mode="natural",
               seed=2)
    r = one(t, HOT)
    by = {s: v["verdict"] for s, v in r["verdict_by_source"].items()}
    assert r["verdict"] == by["natural"] == DESCRIPTIVE                 # D6-62: described, never tested
    assert r["verdict_by_source"]["natural"][INVALID_FIELD]["verdict"] == "SUPPORTED"
    assert abs(r["descriptive"]["natural"]["q"] - 0.8) < 0.05 and r["descriptive"]["natural"]["W"]["B"] == 0
    assert by["constructed"] == "REFUTED"
    assert not [x for x in r["findings"] if x["finding"] == "source-disagreement"]    # F8: DESCRIPTIVE never disagrees
    rep_e9 = one(Tester(K, {"natural": nat}, constructed_bank=real, mix={"natural": 128, "constructed": 128},
                        mode="e9", seed=2), HOT)
    nat_e9 = rep_e9["verdict_by_source"]["natural"]                     # a registered e9 mix keeps its verdicts
    assert nat_e9["verdict"] == "SUPPORTED" and nat_e9["c6_sci_3"].startswith("C6-SCI-3")
    assert rep_e9["headline_test"] == "pooled-case" and rep_e9["c6_sci_3"].startswith("C6-SCI-3")
    f = [x for x in rep_e9["findings"] if x["finding"] == "source-disagreement"]
    assert f and f[0]["verdicts"] == {s: v["verdict"] for s, v in rep_e9["verdict_by_source"].items()}


def test_untestable_natural_when_natural_cases_are_too_few(world, real):
    """pre = heat > 300 never holds in these natural worlds: UNTESTABLE-NATURAL, whatever the constructed regime
    says (it is reported)."""
    nat = WorldBank([(CFG,) + relayout(CFG, world[0], 9_977_200 + i) for i in range(2)], T=48).run()
    c = make_claim([C(300), R(HEAT), W(L.LT)], [R(HEAT)], 100, 2 ** 31 - 1, 1, 1000)
    r = one(Tester(K, {"natural": nat}, constructed_bank=real, mix={"natural": 128, "constructed": 128},
                   mode="natural", seed=3), c)
    nv = r["verdict_by_source"]["natural"]
    assert r["verdict"] == DESCRIPTIVE and nv["N"] == 0 and nv["n"] == 0
    assert nv[INVALID_FIELD] == {"verdict": "UNTESTABLE", "detail": UNTESTABLE_NATURAL}
    assert r["verdict_by_source"]["constructed"]["verdict"] != "UNTESTABLE"


def test_whole_bank_budget_finds_rare_natural_preconditions(world):
    """A 1%-frequent precondition: e9's 10 x n attempts find a handful; natural mode searches the whole bank."""
    nat = synth(world, 4, rate_flag=0.01, T=64, n_worlds=4)
    e9 = one(Tester(K, {"natural": nat}, mix={"natural": 256}, mode="e9", seed=5), HOT)
    nm = one(Tester(K, {"natural": nat}, mix={"natural": 256}, mode="natural", seed=5), HOT)
    assert e9["per_source"]["natural"]["n"] < 64 <= nm["per_source"]["natural"]["n"]
    assert nm["per_source"]["natural"]["attempts"] > e9["per_source"]["natural"]["attempts"]
    assert nm["verdict"] == DESCRIPTIVE and nm["descriptive"]["natural"]["N"] >= 64


def test_visited_counterexamples_are_a_filter_finding(world):
    """An author who visited the claim's counterexamples hides them from the test (the 3x3 unseen filter discards
    them); the audit of the discarded cases makes that a finding."""
    nat = synth(world, 6, hot_if=0.6)
    hidden = set()
    for f in nat.fields:
        for t in range(f.shape[0] - 1):
            ys, xs = np.nonzero((f[t, M0] == 1) & (f[t + 1, HEAT] < 200))
            for y, x in zip(ys.tolist(), xs.tolist()):
                hidden.add(local_hash(f[t], y, x, NB))
    t = Tester(K, {"natural": nat}, mix={"natural": 256}, mode="natural", seed=7)
    r = one(t, make_claim(HOT.pre, HOT.obs, 200, 400, 1, 1000), hashes=hidden)
    fa = r["per_source"]["natural"]["filter_audit"]
    assert fa["kept_rate"] > 0.95 and fa["discarded_rate"] < 0.05 and fa["significant"]
    assert any(x["finding"] == "filter-sensitivity" for x in r["findings"])
    clean = one(t, make_claim(HOT.pre, HOT.obs, 200, 400, 1, 600))
    assert not any(x["finding"] == "filter-sensitivity" for x in clean["findings"])


def test_declared_regimes_are_reported_per_regime(world, real):
    assert SAMPLERS["uniform"] == Sampler() and SAMPLERS["uniform"].declared()["matter"] == [0, 12]
    sp = SAMPLERS["sparse"].declared()
    assert sp["name"] == "sparse" and sp["p_species"] < 1 and sp["heat"][1] < 400
    nat = synth(world, 8)
    t = Tester(K, {"natural": nat}, constructed_bank=real, mode="natural", seed=9,
               mix={"natural": 128, "constructed": 64, "constructed:sparse": 64},
               samplers={"sparse": SAMPLERS["sparse"]})
    led = ClaimLedger(K)
    led.add("a", 1, words=encode_words(HOT))
    led.freeze()
    rep = t.test(led)
    assert set(rep["regimes"]) == {"constructed", "constructed:sparse"}
    assert rep["regimes"]["constructed:sparse"]["name"] == "sparse"
    r = rep["claims"][0]
    assert set(r["verdict_by_source"]) == {"natural", "constructed", "constructed:sparse"}
    assert r["per_source"]["constructed:sparse"]["regime"]["name"] == "sparse"
    assert "findings" in rep["learners"]["a"]


def test_sparse_regime_draws_are_sparse(world, real):
    p, _ = world
    g = np.random.default_rng(0)
    s = sources.construct(CFG, p, real.states[0][16], 5, 5, g, SAMPLERS["sparse"])
    m = np.asarray(s["cell_matter"])[4:7, 4:7]
    assert m.max() <= 3 and (m == 0).mean() > 0.4


def test_natural_threshold_may_only_tighten(world):
    assert Thresholds(n_min_natural=128).tightened_from_defaults() == []
    assert Thresholds(n_min_natural=16).tightened_from_defaults() == ["n_min_natural"]
    with pytest.raises(ValueError, match="natural source"):
        Tester(K, {"shifted": synth(world, 10, name="shifted")}, mix={"shifted": 256}, mode="natural")


def test_layout_holdout_keeps_visited_counterexamples_in_the_test(world):
    """The mitigation: with unseen="layout" the natural source is a held-out layout and every case counts; the
    author's visits no longer remove counterexamples, and the seen/unseen audit still reports the difference."""
    nat = synth(world, 6, hot_if=0.6)
    hidden = set()
    for f in nat.fields:
        for t in range(f.shape[0] - 1):
            ys, xs = np.nonzero((f[t, M0] == 1) & (f[t + 1, HEAT] < 200))
            for y, x in zip(ys.tolist(), xs.tolist()):
                hidden.add(local_hash(f[t], y, x, NB))
    claim = make_claim(HOT.pre, HOT.obs, 200, 400, 1, 1000)            # claims 0.98; the law gives 0.6
    hashed = one(Tester(K, {"natural": nat}, mix={"natural": 256}, mode="natural", seed=7), claim, hashes=hidden)
    held = one(Tester(K, {"natural": nat}, mix={"natural": 256}, mode="natural", seed=7, unseen="layout"), claim,
               hashes=hidden)
    assert hashed["verdict_by_source"]["natural"]["hit_rate"] > 0.95             # counterexamples hidden
    assert abs(held["verdict_by_source"]["natural"]["hit_rate"] - 0.6) < 0.1     # counterexamples kept
    assert hashed["descriptive"]["natural"]["q"] > 0.95 and abs(held["descriptive"]["natural"]["q"] - 0.6) < 0.05
    assert held["verdict"] == DESCRIPTIVE
    assert held["verdict_by_source"]["natural"][INVALID_FIELD]["verdict"] in ("OVERCONFIDENT", "REFUTED")
    fa = held["per_source"]["natural"]["filter_audit"]
    assert fa["layout_holdout"] and fa["significant"]
    with pytest.raises(ValueError, match="layout"):
        Tester(K, {"natural": nat}, mix={"natural": 256}, mode="e9", unseen="layout")


def test_trivial_but_refuted_under_its_condition_is_cond_refuted(world):
    """N19.3: an event almost always true without the condition (b >= 1 - 2^-6) keeps the class TRIVIAL, but a claim
    that fails under its own condition gets detail COND-REFUTED and a finding."""
    nat = synth(world, 12, rate_flag=0.005, hot_if=1.0, T=64, n_worlds=6)
    claim = make_claim([C(0), R(M0), W(L.LT)], [R(HEAT)], 0, 199, 1, 1000)     # "stays cool" where it gets hot
    r = one(Tester(K, {"natural": nat}, mix={"natural": 256}, mode="natural", seed=13), claim)
    nv = r["verdict_by_source"]["natural"]
    assert r["verdict"] == DESCRIPTIVE and nv[INVALID_FIELD]["verdict"] == "TRIVIAL", nv
    assert nv[INVALID_FIELD]["detail"] == "COND-REFUTED"            # the classifier's N19.3 rule, kept as invalid
    assert nv["hit_rate"] < 0.1 and nv["baseline_b"] >= 1 - 2 ** -6
    assert not any(f["finding"] == "cond-refuted" for f in r["findings"])     # no finding from a DESCRIPTIVE source
    ok = one(Tester(K, {"natural": nat}, mix={"natural": 256}, mode="natural", seed=13),
             make_claim(TRUE_PRE, [R(HEAT)], 0, 399, 1, 1016))
    assert ok["verdict_by_source"]["natural"][INVALID_FIELD].get("detail") != "COND-REFUTED"


TRUE_PRE = [C(0), C(0), W(L.EQ)]
