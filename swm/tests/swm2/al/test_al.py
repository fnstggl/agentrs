"""E2a: choosers see only the answers they asked for; scoring vectors are never asked; learners are consistent and deterministic."""
import numpy as np
import pytest

from swm2.al.boolean import INFER, Feats, TableOracle, fit, int_of, relevant
from swm2.al.query import CHOOSERS, choose, replay


def _oracle(f: np.ndarray, n: int, score_frac: float = 0.25, seed: int = 0) -> TableOracle:
    N = 1 << n
    sm = np.zeros(N, bool)
    sm[np.random.default_rng(seed).permutation(N)[:int(N * score_frac)]] = True
    return TableOracle(n, int_of(f), (1 << N) - 1, sm)


def _fn(n: int, seed: int = 1) -> np.ndarray:
    x = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
    r = np.random.default_rng(seed)
    return ((x[:, 0] & x[:, 3]) | (x[:, 1] ^ x[:, 5]) | (r.random(1 << n) < 0.05)).astype(np.uint8)


def _scorer(F):
    return F[:, 0] + 0.3 * F[:, 5] - 0.1 * F[:, 2]


@pytest.mark.parametrize("chooser", CHOOSERS)
def test_changing_every_unrevealed_label_changes_nothing(chooser):
    n = 8
    f = _fn(n)
    A = _oracle(f, n)
    sa = choose(A, chooser, [1, 2], [3, 4], budgets=(8, 16, 32, 64), scorer=_scorer)
    asked = np.zeros(1 << n, bool)
    asked[A.code(np.array(sa.X))] = True
    g = np.where(asked, f, 1 - f).astype(np.uint8)                       # every label the chooser did not reveal is flipped, scoring vectors included
    B = _oracle(g, n)
    sb = choose(B, chooser, [1, 2], [3, 4], budgets=(8, 16, 32, 64), scorer=_scorer)
    assert np.array_equal(np.array(sa.X), np.array(sb.X)) and sa.Y == sb.Y
    X, Y = sa.labelled()
    probe = (np.arange(1 << n)[:, None] >> np.arange(n) & 1).astype(np.uint8)
    for kind in INFER + ("mlp",):
        pa = fit(kind, X, Y, Feats(n), np.random.default_rng(5)).predict(probe)
        pb = fit(kind, *sb.labelled(), Feats(n), np.random.default_rng(5)).predict(probe)
        assert np.array_equal(pa, pb), kind


@pytest.mark.parametrize("chooser", CHOOSERS)
def test_scoring_vectors_are_never_asked_and_start_is_shared(chooser):
    n = 7
    o = _oracle(_fn(n, 2), n, score_frac=0.4)
    st = choose(o, chooser, [9, 9], [chooser == "random", 1], scorer=_scorer)
    codes = o.code(np.array(st.X))
    assert not o.score[codes].any()
    assert len(set(codes.tolist())) == len(codes)
    first = choose(o, "random", [9, 9], [7, 7], budgets=(8,))
    assert np.array_equal(np.array(st.X[:8]), np.array(first.X[:8]))


def test_learners_fit_their_evidence_and_find_relevant_inputs():
    n = 9
    f = _fn(n, 3)
    o = _oracle(f, n)
    st = choose(o, "random", [1], [2], budgets=(256,))
    X, Y = st.labelled()
    for kind in ("tree", "dnf", "fringe"):
        assert np.array_equal(fit(kind, X, Y, Feats(n), np.random.default_rng(0)).predict(X), Y), kind
    Xp = np.array([[0] * n, [0] * n], np.uint8)
    Xp[1, 4] = 1
    assert relevant(np.vstack([X, Xp]), np.r_[Y, 0, 1].astype(np.uint8)) == sorted(set(relevant(X, Y)) | {4})


def test_replay_is_deterministic():
    n = 8
    o = _oracle(_fn(n, 4), n)
    st = choose(o, "disagreement", [1], [2], budgets=(8, 32, 128))
    X, Y = np.array(st.X), np.array(st.Y)
    a = replay(o, X, Y, ("tree", "vote", "mlp"), 3, budgets=(8, 32, 128))
    b = replay(o, X, Y, ("tree", "vote", "mlp"), 3, budgets=(8, 32, 128))
    assert a == b
    assert a["tree"][-1]["berr"] <= a["tree"][0]["berr"] + 1e-9


def test_combination_weights_cover_only_the_combined_learners():
    """Learned update rules weight the five inference methods; an extra replayed learner (the neural baseline) must not shift them."""
    n = 8
    o = _oracle(_fn(n, 4), n)
    st = choose(o, "random", [1], [2], budgets=(8, 32, 128))
    X, Y = np.array(st.X), np.array(st.Y)
    w = np.r_[np.ones(len(INFER)), 0.0]
    a = replay(o, X, Y, list(INFER) + ["mlp"], 3, budgets=(8, 32, 128), combos={"c": w}, combo_kinds=INFER)
    b = replay(o, X, Y, list(INFER), 3, budgets=(8, 32, 128), combos={"c": w})
    assert a["c"] == b["c"]
