"""Minimal invariant tests for crl.py.  Run: taskset -c 103 python test_crl.py"""
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crl import CRL  # noqa: E402

rng = np.random.default_rng(0)
N_IN = 32


def sample(f, K, eps=0.05):
    X = rng.integers(0, 2, size=(K, N_IN), dtype=np.uint8)
    y = f(X).astype(np.uint8)
    y[rng.random(K) < eps] ^= 1
    return X, y


def test_recovers_planted_pair():
    g = CRL(N_IN, lik='det')
    f = lambda X: X[:, 3] ^ X[:, 17]
    g.learn_task('a', *sample(f, 64))
    Xt = rng.integers(0, 2, size=(2000, N_IN), dtype=np.uint8)
    assert (g.predict('a', Xt) == f(Xt)).mean() == 1.0
    assert g.heads['a'][0] == 'unit'


def test_composition_uses_library_and_is_shallow():
    g = CRL(N_IN, lik='det')
    A = lambda X: X[:, 0] ^ X[:, 1]
    C = lambda X: X[:, 5] & (1 - X[:, 9])
    B = lambda X: A(X) ^ C(X)            # 4 raw bits, parity-like: one f2 step in library coordinates
    g.learn_task('A', *sample(A, 64))
    g.learn_task('C', *sample(C, 64))
    g.learn_task('B', *sample(B, 64))
    Xt = rng.integers(0, 2, size=(2000, N_IN), dtype=np.uint8)
    assert (g.predict('B', Xt) == B(Xt)).mean() == 1.0
    hb = g.heads['B'][1]
    assert set(g.units[hb - N_IN][0]) == {g.heads['A'][1], g.heads['C'][1]}, 'B should be T(A, C)'
    # the same task from raw inputs only (no library) is not reachable by one reaction
    r = CRL(N_IN, lik='det', use_library=False)
    r.learn_task('B', *sample(B, 64))
    assert (r.predict('B', Xt) == B(Xt)).mean() < 0.9


def test_units_never_change():
    g = CRL(N_IN, lik='det')
    funcs = [lambda X, i=i: X[:, i] ^ X[:, (i + 7) % N_IN] for i in range(6)]
    snaps = {}
    Xp = rng.integers(0, 2, size=(512, N_IN), dtype=np.uint8)
    for k, f in enumerate(funcs):
        g.learn_task(k, *sample(f, 64))
        F = g.features(Xp)
        for u in range(len(g.units)):
            snaps.setdefault(u, F[:, N_IN + u].copy())
    F = g.features(Xp)
    for u, v in snaps.items():
        assert np.array_equal(F[:, N_IN + u], v), f'unit {u} changed'


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('PASS', name)
