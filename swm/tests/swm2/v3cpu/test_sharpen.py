"""Words that go on learning: they start exactly at their point, move only by the rows they are given, never get worse on rows kept back, and the common readout cannot see a question's label"""
import numpy as np
import torch

from swm2.investigation import episodes as E
from swm2.v3cpu import sharpen as SH
from swm2.v3cpu import space as SP


def tiny():
    torch.manual_seed(0)
    return SP.Space(d=4, width=24, waves=4).eval()


def test_a_free_word_starts_at_its_point():
    s, z, x = tiny(), torch.randn(4), np.random.default_rng(0).normal(size=(2, 200))
    assert np.allclose(SH.Free(s, z)(*x), SP.Point(s, z)(*x), atol=1e-5)
    a, b = SH.Free(s, None, seed=1), SH.Free(s, None, seed=2)
    assert not np.allclose(a(*x), b(*x)) and not np.allclose(a(*x), SP.Point(s, z)(*x))
    before = {k: v.clone() for k, v in s.state_dict().items()}
    SH.sharpen(SH.Free(s, z), [toy(0)], steps=10, every=5)
    assert all(torch.equal(v, before[k]) for k, v in s.state_dict().items())                  # the space itself stays as it is


def toy(seed, wrong=False):
    r = np.random.default_rng(seed)
    X = r.normal(size=(SH.ROWS + 64, 4)).astype(np.float32)
    v = np.hypot(X[:, 0], X[:, 1]) - np.hypot(X[:, 2], X[:, 3])
    y = (v > 0).astype(int)
    return X, r.permutation(y) if wrong else y, 2


def test_a_word_learns_from_problems_and_not_from_noise():
    """Judged by what a word is for: a fresh problem. (Its correlation with the operation is not fixed by such problems: any one-to-one change of it serves the readout as well)"""
    s, (X, y, k) = tiny(), toy(9)

    def fresh(w):
        V = np.stack([w(X[:, 0], X[:, 1]), w(X[:, 2], X[:, 3])], 1)
        return -np.log(SH.readout(V[:64], y[:64], k, V[256:])[np.arange(len(y) - 256), y[256:]]).mean()
    log, start = [], fresh(SH.Free(s, torch.zeros(4)))
    good, bad = (SH.sharpen(SH.Free(s, torch.zeros(4)), [toy(i, w) for i in range(3)], steps=200, trace=log) for w in (False, True))
    assert fresh(good) < start - .08 and fresh(good) < fresh(bad) - .08 and min(log[0]) < log[0][0] - .1 and min(log[1]) > log[1][0] - .02


def test_the_readout_learns_and_gives_probabilities():
    X, y, k = toy(5)
    for n in (8, 64):
        p = SH.readout(X[:n], y[:n], k, X[SH.ROWS:])
        assert p.shape == (64, 2) and np.allclose(p.sum(1), 1) and p.min() > 0
    q = np.stack([np.hypot(X[:, 0], X[:, 1]), np.hypot(X[:, 2], X[:, 3])], 1)
    l = lambda V, n: -np.log(SH.readout(V[:n], y[:n], k, V[SH.ROWS:])[np.arange(64), y[SH.ROWS:]]).mean()
    assert l(q, 512) < l(q, 32) and l(q, 128) < l(X, 128)


def test_problems_hold_both_pairs_in_their_told_order():
    X, y, k = SH.problem(("test sharpen", 0), "angle", E.TRAIN_FAM, 256, 64)
    assert X.shape == (320, 4) and len(y) == 320 and set(np.unique(y)) <= set(range(k))
    A, b, _ = SH.problem(("test sharpen", 0), "angle", E.TRAIN_FAM, 256, 64)
    assert np.array_equal(X, A) and np.array_equal(y, b)


def test_which_way_round_a_word_reads():
    s, z = tiny(), torch.randn(4, generator=torch.Generator().manual_seed(2))
    import swm2.v3cpu.ask as AS
    r, P = np.random.default_rng(0), []
    for _ in range(3):
        X = r.normal(size=(32, 5)).astype(np.float32)
        v = SP.Point(s, z)(X[:, 1], X[:, 0])                                                 # the operation reads (0, 1) the other way round than the word
        P.append((X, (v > np.median(v)).astype(int), 2))
    assert SH.flip(s, z, [AS.seen([(0, 1), (2, 3)], P)]) and not SH.flip(s, z, [AS.seen([(1, 0), (2, 3)], P)])
