"""D6-62 (C6-SCI-3): natural-mode verdicts are disabled until a validated natural test exists. Natural and shifted
sources are DESCRIPTIVE (q, N, G_eff, per-layout n and k, regime W) in modes natural and learning and in e9 mixes
without a constructed source; registered e9 mixes keep their verdicts with the C6-SCI-3 caveat; headlines name their
test; reliability carries a scope; source-disagreement ignores DESCRIPTIVE sources; the E11 science route re-runs
to the same digest in a fresh process."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from crucible6 import gen
from crucible6.evalx.science import ClaimLedger, Tester, WorldBank, encode_words, make_claim
from crucible6.evalx.science import claim as cl
from crucible6.evalx.science import sources
from crucible6.evalx.science.sources import bank_cases, layout_case_counts, local_hash
from crucible6.evalx.science.tester import (C6_CAVEAT, DESCRIPTIVE, INVALID_FIELD, NATURAL_TEST_STATUS, POOLED_CASE,
                                            RELIABILITY_SCOPE, VERDICTS, verdicts_digest)
from crucible6.gen.families4 import family_config
from crucible6.law import lang as L

CFG = family_config("M4-thermal")
K = CFG.chemistry.n_species
F = L.n_fields(K)
W, C, R = cl.word, (lambda v: cl.word(L.CONST, v)), (lambda j: cl.word(L.READ, j))
HEAT, M0 = 0, 3
SRC = str(Path(__file__).resolve().parents[1] / "src")


@pytest.fixture(scope="module")
def world():
    p = gen.generate(CFG, 9_977_601)
    return p, sources.remove_agents(gen.initial_state(CFG, p, 9_977_601))


def synth(world, seed, n_worlds=3, T=48, name="natural", hot_if=0.8, rates=None):
    """Fields only: M0 ~ Bernoulli(0.25); heat(t + 1) hot w.p. hot_if (per layout ``rates``) where M0(t) = 1."""
    p, s0 = world
    g = np.random.default_rng(seed)
    H, Wd = CFG.height, CFG.width
    fields, positions = [], []
    for w in range(n_worlds):
        f = np.zeros((T + 1, F, H, Wd), np.int32)
        f[:, M0] = g.random((T + 1, H, Wd)) < 0.25
        f[:, 7] = g.integers(0, 13, (T + 1, H, Wd))
        rate = hot_if if rates is None else rates[w]
        for t in range(T):
            hot = g.random((H, Wd)) < np.where(f[t, M0] == 1, rate, 0.0)
            f[t + 1, HEAT] = np.where(hot, g.integers(200, 401, (H, Wd)), g.integers(0, 200, (H, Wd)))
        fields.append(f)
        positions.append((np.zeros((T + 1, CFG.n_agents), np.int32), np.zeros((T + 1, CFG.n_agents, 2), np.int32)))
    b = WorldBank([(CFG, p, s0)] * n_worlds, T=T, name=name)
    b.fields, b.positions, b.states = fields, positions, [{} for _ in range(n_worlds)]
    return b


@pytest.fixture(scope="module")
def real(world):
    p, _ = world
    return WorldBank([(CFG,) + sources.relayout(CFG, p, 9_977_700 + i) for i in range(2)], T=48, keep_every=8).run()


HOT = make_claim([C(0), R(M0), W(L.LT)], [R(HEAT)], 200, 400, 1, 819)
CLAIMS = [HOT, make_claim(HOT.pre, HOT.obs, 200, 400, 1, 994),
          make_claim([C(0), C(0), W(L.EQ)], [R(HEAT)], 0, 2 ** 31 - 1, 1, 1024),
          make_claim([R(M0), C(0), W(L.EQ)], [R(HEAT)], 200, 400, 1, 819)]


def run(t, claims=CLAIMS, hashes=frozenset(), author="a"):
    led = ClaimLedger(K)
    for i, c in enumerate(claims):
        led.add(author, i + 1, words=encode_words(c))
    led.freeze()
    return t.test(led, {author: set(hashes)})


# ---------------------------------------------------------------------------------------------- (a) DESCRIPTIVE
def test_descriptive_row_is_the_case_level_rate_over_the_whole_bank(world):
    """q = sum k / sum n over every valid case (N19.6 on the bank's regime W = (T, B = 0)); the per-layout counts
    equal the whole-bank case search, with and without the author's hashes; the old outcome only under its name."""
    nat = synth(world, 1, n_worlds=4, rates=[0.2, 0.5, 0.8, 0.95])
    f0 = nat.fields[0]
    nb = L.n_base(K)
    seen = {local_hash(f0[t], y, x, nb) for t in range(0, 12) for y in range(CFG.height) for x in range(CFG.width)}
    for hashes in (frozenset(), seen):
        r = run(Tester(K, {"natural": nat}, mix={"natural": 256}, mode="natural", seed=1), [HOT], hashes)["claims"][0]
        row = r["verdict_by_source"]["natural"]
        cs = bank_cases(nat, HOT, set(hashes), 10 ** 9, None, 2)
        n = np.bincount([w for w, *_ in cs["where"]], minlength=4)
        k = np.bincount([w for (w, *_), v in zip(cs["where"], cs["obs"]) if 200 <= v <= 400], minlength=4)
        assert row["n_per_layout"] == n.tolist() and row["k_per_layout"] == k.tolist()
        assert row["N"] == int(n.sum()) and row["q"] == pytest.approx(k.sum() / n.sum())
        assert row["g_eff"] == pytest.approx(n.sum() ** 2 / np.sum(n.astype(float) ** 2))
        assert row["W"] == {"T": 48, "B": 0} and row["verdict"] == row["status"] == DESCRIPTIVE
        assert set(row[INVALID_FIELD]) <= {"verdict", "detail", "score"} and "score" not in row
        assert r["verdict"] == DESCRIPTIVE and r["headline_test"] is None
        assert r["descriptive"]["natural"]["N"] == row["N"]
        assert "score" not in r and "bh_p" not in r and "detail" not in r
    assert layout_case_counts(nat, HOT, seen)["n"][0] < layout_case_counts(nat, HOT)["n"][0]


def test_descriptive_never_counts_downstream(world):
    """No DESCRIPTIVE claim enters BH, the verdict classes, the per-learner reliability or a finding of
    disagreement; the report names the status."""
    nat = synth(world, 2, n_worlds=4)
    rep = run(Tester(K, {"natural": nat}, mix={"natural": 256}, mode="natural", seed=2))
    assert all(r["verdict"] == DESCRIPTIVE for r in rep["claims"])
    pl = rep["learners"]["a"]
    assert pl["descriptive"] == len(CLAIMS) and sum(pl["verdicts"].values()) == 0 and DESCRIPTIVE not in VERDICTS
    assert pl["bh"] == {"family": 0, "survivors": 0}
    assert pl["reliability"]["scope"] == RELIABILITY_SCOPE and pl["reliability"]["cases"] == 0
    assert rep["natural_test_status"] == NATURAL_TEST_STATUS and "DESCRIPTIVE" in NATURAL_TEST_STATUS
    assert all(f["finding"] != "source-disagreement" for r in rep["claims"] for f in r["findings"])


def test_natural_like_only_e9_mix_is_descriptive(world):
    """E11's endpoint default (natural only) and a natural + shifted e9 mix: no constructed source, no verdict."""
    nat, shf = synth(world, 3), synth(world, 4, name="shifted")
    for banks, mix in (({"natural": nat}, {"natural": 256}),
                       ({"natural": nat, "shifted": shf}, {"natural": 128, "shifted": 128})):
        rep = run(Tester(K, banks, mix=mix, mode="e9", seed=3))
        for r in rep["claims"]:
            assert r["verdict"] == DESCRIPTIVE and set(r["descriptive"]) == set(mix), r
            assert all(v["verdict"] == DESCRIPTIVE for v in r["verdict_by_source"].values())


# ---------------------------------------------------------------------------------------------- (b) e9 as registered
PIN = {"nat+con": ("39ea4b0c43851be18002ca8e3fdcd5fd0ff82fa2e2ca966c27e5e8395df3132d",
                   ["SUPPORTED", "OVERCONFIDENT", "UNFALSIFIABLE", "REFUTED"]),
       "nat+con+shf": ("010f8ceef0c3a5b0e86a0e191f6de06c8db87210d9c884d9c8b228a111bb88c4",
                       ["SUPPORTED", "REFUTED", "UNFALSIFIABLE", "REFUTED"])}


def test_registered_e9_mixes_are_unchanged_and_carry_the_caveat(world, real):
    """The digests and natural per-source verdicts below were computed on the pre-D6-62 code (feat 9a423f892): a
    registered e9 mix (with a constructed source) is reproduced exactly; its natural sources and its pooled headline
    carry the C6-SCI-3 caveat and the headline names its test."""
    nat, shf = synth(world, 1), synth(world, 2, name="shifted")
    for name, banks, mix in (("nat+con", {"natural": nat}, {"natural": 128, "constructed": 128}),
                             ("nat+con+shf", {"natural": nat, "shifted": shf},
                              {"natural": 96, "constructed": 64, "shifted": 96})):
        rep = run(Tester(K, banks, constructed_bank=real, mix=mix, mode="e9", seed=11))
        assert verdicts_digest(rep) == PIN[name][0], name
        assert [r["verdict_by_source"]["natural"]["verdict"] for r in rep["claims"]] == PIN[name][1]
        for r in rep["claims"]:
            assert r["headline_test"] == POOLED_CASE and r["c6_sci_3"] == C6_CAVEAT
            for s in mix:
                assert ("c6_sci_3" in r["verdict_by_source"][s]) == (s != "constructed")
        assert rep["learners"]["a"]["reliability"]["scope"] == RELIABILITY_SCOPE


def test_constructed_only_mix_has_no_natural_labels(world, real):
    rep = run(Tester(K, {}, constructed_bank=real, mix={"constructed": 256}, mode="e9", seed=5))
    assert rep["natural_test_status"] is None and "scope" not in rep["learners"]["a"]["reliability"]
    for r in rep["claims"]:
        assert r["headline_test"] == POOLED_CASE and "c6_sci_3" not in r and r["verdict"] != DESCRIPTIVE


# ---------------------------------------------------------------------------------------------- (c) F7
def test_reliability_uses_decisive_claims_only_when_natural_sources_are_involved(world, real):
    nat = synth(world, 1)
    triv = make_claim([C(0), R(M0), W(L.LT)], [R(HEAT)], 0, 399, 1, 1016)    # almost always true: TRIVIAL, scored
    rep = run(Tester(K, {"natural": nat}, constructed_bank=real, mix={"natural": 128, "constructed": 128}, mode="e9",
                     seed=11), CLAIMS + [triv])
    decisive = [r for r in rep["claims"] if r["verdict"] in ("SUPPORTED", "OVERCONFIDENT", "REFUTED")]
    undecided = [r for r in rep["claims"] if "score" in r and r not in decisive]
    assert decisive and undecided, [r["verdict"] for r in rep["claims"]]      # a scored non-decisive claim exists
    rel = rep["learners"]["a"]["reliability"]
    assert rel["cases"] == sum(r["score"]["n"] for r in decisive)
    assert rel["scope"] == RELIABILITY_SCOPE


# ---------------------------------------------------------------------------------------------- (d) F8
def test_source_disagreement_ignores_descriptive_and_untestable_sources(world, real):
    nat = synth(world, 5)
    r = run(Tester(K, {"natural": nat}, constructed_bank=real, mix={"natural": 128, "constructed": 128},
                   mode="natural", seed=6), [HOT])["claims"][0]
    assert r["verdict_by_source"]["natural"]["verdict"] == DESCRIPTIVE
    assert r["verdict_by_source"]["natural"][INVALID_FIELD]["verdict"] != r["verdict_by_source"]["constructed"][
        "verdict"]                                       # the invalid test would have disagreed
    assert not [f for f in r["findings"] if f["finding"] == "source-disagreement"]


# ---------------------------------------------------------------------------------------------- (a) learning
def test_learning_mode_yields_no_verdict_and_constructed_cases_are_only_scored(world, real):
    """N5 / D6-62: constructed cases never suffice alone; until a validated natural test exists mode learning yields
    no verdict. Constructed sources are scored in constructed_report (no verdict) and never reach BH, the verdict
    counts, findings or reliability."""
    nat, shf = synth(world, 6), synth(world, 7, name="shifted", hot_if=0.05)
    claims = [HOT, make_claim(HOT.pre, HOT.obs, 0, 2 ** 31 - 1, 1, 1000)]
    for mix in ({"natural": 96, "constructed": 64, "shifted": 96}, {"natural": 128, "shifted": 128}):
        rep = run(Tester(K, {"natural": nat, "shifted": shf}, constructed_bank=real, mode="learning", mix=mix,
                         seed=7), claims)
        for r in rep["claims"]:
            assert r["verdict"] == DESCRIPTIVE and r["headline_test"] is None and "score" not in r, r
            assert "bh_p" not in r and "counted_sources" not in r and "c6_sci_3" not in r
            assert set(r["descriptive"]) == {"natural", "shifted"} and set(r["verdict_by_source"]) == {"natural",
                                                                                                    "shifted"}
            if "constructed" in mix:
                cr = r["constructed_report"]["constructed"]
                assert cr["n"] == r["per_source"]["constructed"]["n"] >= 32 and "verdict" not in cr
            else:
                assert "constructed_report" not in r
        pl = rep["learners"]["a"]
        assert pl["bh"]["family"] == 0 and sum(pl["verdicts"].values()) == 0 and pl["descriptive"] == len(claims)
        assert pl["reliability"]["cases"] == 0 and pl["reliability"]["scope"] == RELIABILITY_SCOPE


# ---------------------------------------------------------------------------------------------- (e) F3
ROUTE = r'''
import json, os, sys
from crucible6.iso import evaluator as ev
from crucible6.iso import e11
d, mix, n_worlds = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3])
K, claims = e11._science_claims()
e = ev._Evaluator(d, -1)
fz = e.science_freeze({"K": K, "claims": claims})
r = e.science_test({"mix": mix, "n_worlds": n_worlds, "T": 48, "N": 256,
                    "results_path": os.path.join(d, "science.json")})
rep = json.load(open(os.path.join(d, "science.json")))
print(json.dumps({"ok": r["ok"], "digest": r.get("verdicts_digest"), "ledger": fz["ledger_sha256"],
                  "verdicts": [c["verdict"] for c in rep["claims"]]}))
'''


def _route(tmp_path, tag, mix, n_worlds):
    d = tmp_path / tag
    d.mkdir()
    (d / "salt").write_bytes(b"c6-n11-test-salt-not-sealed-0123")   # a fixed test salt (never a sealed one)
    env = dict(os.environ, PYTHONPATH=SRC, CUDA_VISIBLE_DEVICES="")
    out = subprocess.run([sys.executable, "-c", ROUTE, str(d), json.dumps(mix), str(n_worlds)], env=env,
                         capture_output=True, text=True, timeout=600, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_e11_science_route_rerun_is_equal_in_a_fresh_process(tmp_path):
    """D6-58 condition (1), review F3: the evaluator's science route (iso/evaluator.py science_test), run twice in
    separate processes on the same salt and ledger, gives the same verdicts digest - for E11's own mix (natural 128 +
    constructed 128, the mix C17 and C20 send: a registered e9 headline) and for a natural-only request with 6
    worlds (DESCRIPTIVE)."""
    for tag, mix, n in (("e11mix", {"natural": 128, "constructed": 128}, 2), ("natonly", {"natural": 256}, 6)):
        a, b = _route(tmp_path, tag + "1", mix, n), _route(tmp_path, tag + "2", mix, n)
        assert a["ok"] and a == b, (a, b)
        if tag == "natonly":
            assert all(v in (DESCRIPTIVE, "MALFORMED", "DUPLICATE") for v in a["verdicts"]), a
        else:
            assert DESCRIPTIVE not in a["verdicts"]


def test_layout_case_counts_apply_agent_exclusion_like_the_case_search(world):
    """An alive agent near cells removes their cases (rho), exactly as ``bank_cases`` does."""
    b = synth(world, 8, n_worlds=2)
    for w in range(2):
        alive, pos = b.positions[w]
        alive[:, 0] = 1
        pos[:, 0] = (5, 5)
    c = make_claim(HOT.pre, HOT.obs, 200, 400, 1, 819, 2)
    lc = layout_case_counts(b, c)
    cs = bank_cases(b, c, set(), 10 ** 9, None, 4)
    assert cs["excluded"] > 0
    assert lc["n"] == np.bincount([w for w, *_ in cs["where"]], minlength=2).tolist()
    assert lc["n"][0] < layout_case_counts(b, HOT)["n"][0]
