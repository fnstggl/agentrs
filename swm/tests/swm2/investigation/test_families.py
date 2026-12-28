"""Third level of learning: a mixture of what old domains taught (experiments/swm3/investigation/families.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../experiments/swm3/investigation"))
import families as A  # noqa: E402
import priors as Q  # noqa: E402
from swm2.investigation import prior as P  # noqa: E402


def _likely(E, C):
    """-2 log likelihood with the noise fitted, over all tasks together"""
    q = l = n = 0
    for f, B, y in E:
        K = B + f @ C @ f.T
        q, l, n = q + y @ np.linalg.solve(K, y), l + np.linalg.slogdet(K)[1], n + len(y)
    return n * np.log(q / n) + l


def _three():
    return np.stack([P.true_covariance(Q.functions(k, 5, ("m",), 300)).cov for k in ("waves", "plaids", "stripes")])


def test_weights_find_the_domain_and_never_make_the_tasks_less_likely():
    C = _three()
    for j, kind in enumerate(("waves", "plaids", "stripes")):
        E = P.experience(Q.rows_of(Q.tasks(kind, 5, ("t",), 12, 48)), P.Guess(C[j]))
        K = A.parts(E, C)
        w = A.weights(*K)
        assert w.argmax() == j and w[j] > 0.6 * w.sum()
        L = [_likely(E, np.einsum("j,jmk->mk", A.weights(*K, rounds=r), C)) for r in (0, 1, 2, 5, 20, 100)]
        assert all(b <= a + 1e-6 for a, b in zip(L, L[1:])) and L[-1] < L[0] - 5


def test_a_pull_to_the_average_keeps_first_impressions_small():
    C = _three()
    K = A.parts(P.experience(Q.rows_of(Q.tasks("stripes", 5, ("t",), 1, 48)), P.Guess(C[2])), C)
    far = [np.abs(A.weights(*K, trust=r) - 1 / 3).max() for r in (0.0, 0.3, 3.0, 1e4)]
    assert far[0] > far[1] > far[2] > far[3] and far[3] < 1e-2


def test_without_tasks_the_learner_expects_the_average_and_a_useless_list_shows():
    C = _three()
    got, w = A.mix([], C)
    assert np.allclose(got, C.mean(0)) and np.allclose(w, 1 / 3) and np.allclose(A.more([], got, 16.0), got) and np.allclose(A.nearest([], C), C.mean(0))
    T = Q.rows_of(Q.tasks("stripes", 5, ("t",), 8, 48))
    W, score = Q.tasks("stripes", 5, ("x",), 16, 48), lambda C: P.Guess(C).answer(W).mean()
    right, wrong = score(A.mix(T, C)[0]), score(A.mix(T, C[:2])[0])
    assert right < wrong - 0.2                                                               # the list without the kind is worse: the gain comes from what is in it


def test_the_held_kind_is_not_among_the_old_domains(tmp_path, monkeypatch):
    monkeypatch.setattr(A.M, "ART", str(tmp_path))
    np.savez(tmp_path / "domains_3.npz", cpu=1.0, **{f"{k} {i}": np.eye(P.M, dtype=np.float32) * (i + 1) for k in A.KINDS for i in range(3)})
    C, names = A.old(3, "rings", 2)
    assert len(C) == 8 and not [n for n in names if n.startswith("rings")] and C.max() == 2 and len(A.old(3)[0]) == 15


def test_old_domains_are_no_world_of_the_examination():
    """Every old domain has a trait of its own, and none is a new domain under another number"""
    t = [Q.FAMILIES["waves"].trait(A.F.S.rng("priors", "trait", "waves", s)) for s in (*range(4), *(100000 + 1000 * s + k for s in range(4) for k in range(12)))]
    assert len(set(np.round(t, 9))) == len(t)
