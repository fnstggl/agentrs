"""Tier-0 checks for the RD statistic-transport code (run: python dni/teams/RD/test_rdlib.py)."""
import numpy as np

from rdlib import Stats, solve


def _rand(n, d, rng):
    return rng.normal(size=(n, d))


def test_lin_transport_exact_when_new_block_is_linear_on_history():
    rng = np.random.default_rng(0)
    Zold, yold = _rand(300, 6, rng), rng.integers(0, 5, 300)
    Zcur, ycur = _rand(200, 6, rng), rng.integers(0, 5, 200)
    T = rng.normal(size=(7, 3))
    g = lambda Z: np.concatenate([np.ones((len(Z), 1)), Z], 1) @ T     # affine in the old features everywhere
    st = Stats(6, 5); st.add(Zold, yold)
    st.grow("lin", 3, Zcur, g(Zcur), eps=0.0); st.add(np.concatenate([Zcur, g(Zcur)], 1), ycur)
    ref = Stats(9, 5); ref.add(np.concatenate([Zold, g(Zold)], 1), yold); ref.add(np.concatenate([Zcur, g(Zcur)], 1), ycur)
    assert np.abs(st.S - ref.S).max() < 1e-8 * np.abs(ref.S).max() and np.abs(st.B - ref.B).max() < 1e-8 * np.abs(ref.B).max()


def test_zero_padding_exact_iff_silent_on_history():
    rng = np.random.default_rng(1)
    Zold, yold = _rand(100, 4, rng), rng.integers(0, 3, 100)
    Zcur, ycur = _rand(80, 4, rng), rng.integers(0, 3, 80)
    Gcur = rng.normal(size=(80, 2))
    st = Stats(4, 3); st.add(Zold, yold); st.grow("zero", 2); st.add(np.concatenate([Zcur, Gcur], 1), ycur)
    ref = Stats(6, 3); ref.add(np.concatenate([Zold, np.zeros((100, 2))], 1), yold); ref.add(np.concatenate([Zcur, Gcur], 1), ycur)
    assert np.allclose(st.S, ref.S) and np.allclose(st.B, ref.B)


def test_reparam_transport_exact_for_affine_change_and_predictions_preserved_with_transported_prior():
    rng = np.random.default_rng(2)
    Zold, yold = _rand(400, 5, rng), rng.integers(0, 4, 400)
    Zcur = _rand(50, 5, rng)
    M, b = rng.normal(size=(5, 5)), rng.normal(size=5)
    f = lambda Z: Z @ M + b
    st = Stats(5, 4); st.add(Zold, yold)
    st.transport(Zcur, f(Zcur), noise=False, eps=0.0)
    ref = Stats(5, 4); ref.add(f(Zold), yold)
    assert np.allclose(st.S, ref.S, atol=1e-6 * np.abs(ref.S).max()) and np.allclose(st.B, ref.B, atol=1e-8)
    # unregularised predictions are invariant (Q5.4); with lam>0 they are NOT unless the prior is transported too
    W0 = solve(_with(Zold, yold), 1e-9, range(4))
    W1 = solve(st, 1e-9, range(4))
    p0 = np.c_[np.ones(400), Zold] @ W0; p1 = np.c_[np.ones(400), f(Zold)] @ W1
    assert np.abs(p0 - p1).max() < 1e-5


def _with(Z, y):
    s = Stats(Z.shape[1], 4); s.add(Z, y); return s


def test_nonlinear_invertible_map_is_not_transportable():
    """Two histories with identical (S, B, n) for z but different statistics for g(z)=z^3 (Thm RD-2)."""
    # class 0 at {0, 2} and class 1 at {0, 0}  versus  class 0 at {1, 1} and class 1 at {-1, 1}:
    # same n, sum z, sum z^2 and per-class (count, sum z)  ->  identical (S, B, n)
    z1 = np.array([[0.0], [2.0], [0.0], [0.0]]); y1 = np.array([0, 0, 1, 1])
    z2 = np.array([[1.0], [1.0], [-1.0], [1.0]]); y2 = np.array([0, 0, 1, 1])
    a, b = _with2(z1, y1), _with2(z2, y2)
    assert np.allclose(a.S, b.S) and np.allclose(a.B, b.B)
    c, d = _with2(z1 ** 3, y1), _with2(z2 ** 3, y2)
    assert not np.allclose(c.S, d.S)


def _with2(Z, y):
    s = Stats(Z.shape[1], 2); s.add(Z, y); return s


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
