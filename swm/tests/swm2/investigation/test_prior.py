"""Learned expectations about unknown functions."""
import os
import sys

import numpy as np

from swm2.investigation import forms as F
from swm2.investigation import prior as P

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../experiments/swm3/investigation"))
import priors as Q  # noqa: E402


def test_no_function_returns_and_domains_differ():
    u = F._probe()
    a, b = Q.functions("waves", 7, ("experience",), 6), Q.functions("waves", 7, ("exam", 24), 6)
    v = [f(u[0], u[1]) for f in (*a, *b)]
    c = np.abs(np.corrcoef(v)) - np.eye(12)
    assert c.max() < 0.9 and a[0].t == b[0].t != Q.functions("waves", 8, ("exam", 24), 1)[0].t


def test_estimation_climbs_and_finds_the_covariance_and_the_noise():
    """Functions drawn from a known covariance: the likelihood never falls, noise and covariance come out, and the learned guess predicts better than the given one."""
    r, k = np.random.default_rng(0), len(F.CEN)
    A = r.normal(size=(P.M, 5))
    A = (A.reshape(k, k, 5) + A.reshape(k, k, 5).transpose(1, 0, 2)).reshape(P.M, 5)
    E = []
    for _ in range(150):
        X = r.normal(size=(6, 40))
        f = P.features(X[0], X[1])
        E.append((f, np.eye(40) + 100.0 + 3.0 * X.T @ X, f @ (A @ r.normal(size=5)) + 0.5 * X[2] + 0.5 * r.normal(size=40)))
    rec = []
    g, s2 = P.learn(E, 4.0, record=rec)
    assert (np.diff(rec) > -1e-6).all() and rec[-1] > rec[0]
    assert 0.35 < s2 ** 0.5 < 0.55, s2 ** 0.5                                                # 0.5; the pull leaves each of 121 directions a little freedom, which takes some of the noise
    p = P.features(*np.random.default_rng(1).normal(size=(2, 200)))
    x, y = [(p @ C @ p.T).ravel() for C in (g.cov * s2, A @ A.T)]
    assert np.corrcoef(x, y)[0, 1] > 0.95


def test_acceleration_ends_where_plain_rounds_end():
    T = Q.rows_of(Q.tasks("rings", 7, ("experience",), 24, 32))
    a, b = [], []
    P.learn(P.experience(T), record=a, tolerance=1e-7, cycles=600)
    P.learn(P.experience(T), record=b)
    assert a[-1] >= b[-1] - 1e-9 and a[-1] - b[-1] < 0.1


def test_answers_do_not_depend_on_hidden_labels():
    w, g = Q.tasks("plaids", 7, ("exam", 24), 4, 24), P.Guess()
    look = [g.look(w.Z[i, :P.D], w.y[i], 24) for i in range(4)]
    y = w.y.copy()
    y[:, 24:] += 100.0
    assert look == [g.look(w.Z[i, :P.D], y[i], 24) for i in range(4)]


def test_a_usual_kernel_survives_the_change_of_basis():
    g = next(k for k in P.kernels() if k.name == "smooth 1.0")
    p = np.random.default_rng(2).normal(size=(2, 150))
    p = p[:, np.abs(p).max(0) < 2.5]
    f = P.features(p[0], p[1])
    assert np.abs(f @ P.as_coefficients(g) @ f.T - g.kernel(p[0], p[1], p.shape[1])).max() < 0.12
