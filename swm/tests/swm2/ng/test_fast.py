"""Tests for the next-generation fast path: K = 0 identity, observer identity, near-miss controls, priors."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ws"))

from swm2.ng import fast as FA  # noqa: E402
from swm2.ng import prior as PR  # noqa: E402
from swm2.ng.nearmiss import NearMissCollector, demo_score, trivial_scores  # noqa: E402
from swm2.ws import dsl  # noqa: E402
from swm2.ws.learner import Config, WakeSleepLearner  # noqa: E402
from swm2.ws.program import Grammar, Registry, enumerate_programs, parse  # noqa: E402
from test_ws_learner import _trained_learner, synth_task  # noqa: E402


def _strip(rec):
    keep = ("solved", "n_found", "found", "order", "selected", "corpus", "evals", "first_evals", "needed_budget",
            "abstractions_used", "ranker_y")
    return {k: rec[k] for k in keep}


def test_empty_fast_state_is_exactly_the_slow_learner():
    L = _trained_learner(recog_base=True)
    t, _ = synth_task("(apply x s_cc4 p_largest a_delete)", "q", 99)
    a = L.wake(t, learn=False, budget=3000)
    st = FA.FastState()
    FA.attach(L, st, FA.FastConfig(kernel="feat"))
    b = L.wake(t, learn=False, budget=3000)
    assert _strip(a) == _strip(b)
    assert [p["phase"] for p in a["phases"]] == [p["phase"] for p in b["phases"]]
    # reset after evidence restores the identity again
    st.items.append(FA.Item(np.zeros_like(a["feats"]), {"x": 1.0}, "verified"))
    c = L.wake(t, learn=False, budget=3000)
    assert any(p["phase"].endswith("+fast") for p in c["phases"])
    st.reset()
    d = L.wake(t, learn=False, budget=3000)
    assert _strip(a) == _strip(d)


def test_observer_does_not_change_search():
    t, _ = synth_task("(apply x s_cc4 p_largest a_delete)", "o", 5)
    G = Grammar(Registry(), dict(dsl.INNATE_LOGW))
    seen = []
    r1 = enumerate_programs(t.demo_in, t.demo_out, t.test_in, G, 2000)
    r2 = enumerate_programs(t.demo_in, t.demo_out, t.test_in, G, 2000, observe=lambda *a: seen.append(a[3]))
    assert [f.text for f in r1.found] == [f.text for f in r2.found] and r1.evals == r2.evals
    assert seen and seen == sorted(seen)


def test_nearmiss_controls():
    x = np.zeros((5, 5), dtype=np.int8)
    x[1, 1] = 3
    x[3, 3] = 4
    y = x.copy()
    y[3, 3] = 0                                    # task deletes one object
    assert demo_score(x, y, x) == 0.0              # identity scores exactly 0
    assert demo_score(x, y, y) == 1.0
    blank = np.zeros_like(y)
    assert demo_score(x, y, blank) < 1.0           # blank fixes the change but breaks a kept cell
    assert demo_score(x, y, np.zeros((4, 4), dtype=np.int8)) == -1.0
    tr = trivial_scores([x], [y])
    col = NearMissCollector([x], [y])
    col(("x",), (x,), 0.0, 1)                      # identity never counts as evidence
    col(("blank",), (blank,), 0.0, 2)
    assert col.floor >= tr["identity"][0]
    assert all(it[0] > col.floor for it in col.items)


def test_posterior_normalised_and_shrinks_to_base():
    P0 = PR.innate()
    for ns in PR.BYT.values():
        assert abs(sum(P0[n] for n in ns) - 1) < 1e-9
    ev = PR.counts(parse("(apply x s_cc4 p_largest a_delete)"))
    P1 = PR.posterior(ev, P0, 2.0)
    for ns in PR.BYT.values():
        assert abs(sum(P1[n] for n in ns) - 1) < 1e-9
    e = parse("(apply x s_cc4 p_largest a_delete)")
    assert PR.bits(e, P1) < PR.bits(e, P0)
    P2 = PR.posterior(ev, P0, 1e9)
    assert abs(PR.bits(e, P2) - PR.bits(e, P0)) < 1e-3


def test_fast_state_makes_a_related_program_cheaper():
    L = WakeSleepLearner(Config(recog_base=True))
    st = FA.FastState()
    FA.attach(L, st, FA.FastConfig(kernel="none", a=2.0))
    t, _ = synth_task("(apply x s_cc4 p_largest a_delete)", "s", 3)
    rec = FA.observe_support(L, t, 20000, st, FA.FastConfig(kernel="none", a=2.0))
    assert rec["corpus"] and len(st) == 1
    P = FA.adapted_P(L, rec["feats"], st, FA.FastConfig(kernel="none", a=2.0), phase="uncond")
    e = parse("(apply x s_cc4 p_smallest a_delete)")
    assert PR.bits(e, P) < PR.bits(e, PR.innate())
