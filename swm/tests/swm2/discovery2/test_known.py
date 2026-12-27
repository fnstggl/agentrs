"""E17: the privileged learner searches real laws, finds a law that is there, and never touches the truth."""
import numpy as np

from swm2.discovery2 import known as K, labs as L, newkinds                                  # noqa: F401
from swm2.discovery2.labs import rng


def test_dial_covers_every_kind_like_a_random_generator():
    for f in (*L.families("train"), *newkinds.NEW):
        r = np.random.default_rng(3)
        n = [K.used_by(f, r.random(K.SIZE)) for _ in range(5)]
        assert max(n) <= K.SIZE
    d = K.Dial(np.random.default_rng(0).random(6000))
    x = np.array([[d.uniform(2, 4), d.integers(3), d.choice([-1.0, 1.0]), d.normal()] for _ in range(1500)])
    assert abs(x[:, 0].mean() - 3) < 0.05 and set(x[:, 1]) == {0, 1, 2} and abs(x[:, 2].mean()) < 0.1 and abs(x[:, 3].std() - 1) < 0.06
    assert sorted(K.Dial(np.random.default_rng(1).random(9)).permutation(5)) == [0, 1, 2, 3, 4]


def test_search_finds_the_law():
    i = L.usable("train", "conduct", 1, first=12000)[0][0]
    w, j, _ = L.cached("train", "conduct", i)
    lab, r, before = L.Lab(w, 1e9), rng("steady exam", 0, *w.key), w.p
    obs = [lab.run(L.sample_action(lab.spec, r)) for _ in range(3)]
    P, v = K.search(w, obs)
    size = np.concatenate([o["y"] for o in obs]).std(0) + 2 * obs[0]["sigma"]
    assert v[0] < K.misfit(w, None, obs, size, law=w) + 0.2 and w.p is before
    assert np.mean(j.errors(K.course(K.candidate(w, P[0]), j)) ** 2) < 0.05


def test_rule():
    f = np.repeat([f"k{i}" for i in range(10)], 2)
    X = {"practised": np.tile([0.0, -0.5, -1.0, -1.5, -1.9, -2.5], (20, 1)), "told the kind": np.tile([-3.0] * 6, (20, 1)), "the law itself": np.full(20, -4.6)}
    assert K.judge(X, f)["build"] and not K.judge(dict(X, **{"told the kind": X["practised"]}), f)["build"]
