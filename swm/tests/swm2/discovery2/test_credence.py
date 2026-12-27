"""Learning how far an explanation may be believed (``credence``), on made-up decisions with a known answer."""
import numpy as np
import pytest

from swm2.discovery2 import credence as K


def hyp(replay, terms, net=True):
    return {"replay": replay, "net": np.zeros(2) if net else None, "eq": [{"terms": [0] * terms}]}


def life(flatter, n=30, seed=0):
    """Two explanations after one run: a rich one that fits its own run better, and the network alone. ``flatter``: the rich one is worse later, although it looks better."""
    r, D = np.random.default_rng(seed), []
    for f in "abcdefgh":
        for i in range(n):
            for k in (1, 8):
                H = [hyp(0.1 + 0.02 * r.random(), 4), hyp(0.3 + 0.02 * r.random(), 0)]
                bad = 0 if flatter and k == 1 else 1
                gap = np.stack([r.normal(size=20) * (1.0 if q == bad else 0.2) for q in range(2)])
                D.append({"family": f, "world": i, "k": k, "x": K.features(H, k), "gap": gap.astype(np.float32), "terms": [4, 0], "bare": [False, False]})
    return D


def test_it_starts_as_the_old_rule():
    H = [hyp(0.1, 2), hyp(0.2, 0), hyp(0.5, 0, False)]
    e = np.log(np.array([0.1, 0.2, 0.5]) + 0.02)
    p = np.exp(-3 * e * 4 - (-3 * e * 4).max())
    assert np.allclose(K.weights(H, 4, K.START), p / p.sum())


def test_a_persons_repair_leaves_only_the_network_after_one_run():
    H = [hyp(0.01, 2), hyp(0.2, 0), hyp(0.5, 0, False)]
    assert np.allclose(K.weights(H, 1, "person"), [0, 1, 0]) and K.weights(H, 2, "person")[0] > 0.9


@pytest.mark.parametrize("flatter", [True, False])
def test_it_learns_when_a_better_fit_deceives(flatter):
    D, new = life(flatter), life(flatter, seed=1)
    th = K.fit(D, 0.001, 200)
    p = K.soft(th)
    one = np.mean([p(d)[0] for d in new if d["k"] == 1])
    late = np.mean([p(d)[0] for d in new if d["k"] == 8])
    assert late > 0.8 and (one < 0.3 if flatter else one > 0.7)
    if flatter:
        assert K.judge(new, p)[1] < K.judge(new, K.soft(K.START))[1] - 0.5


def test_an_explanation_with_more_variants_than_are_kept(monkeypatch):
    """Crash found by the rehearsal of 2026-12-27: ``After`` looked for a variant that had not been carried on."""
    from swm2.discovery2 import grown as W
    from swm2.discovery2 import labs as L
    from swm2.discovery2 import scholar as Z
    from swm2.discovery2.rec import rng
    s = W.After(W.Base("E4.gp_raw"), Z.Library(Z.RICH), seed=0)
    keep, dropped = s.keep_variants, []
    monkeypatch.setattr(s, "keep_variants", lambda *a: (dropped.append(len(keep(*a))), [])[1])
    f = L.families("dev")[0]
    w = L.cached("dev", f, L.usable("dev", f, 1, first=7000, limit=400)[0][0])[0]
    lab, r = L.Lab(w, 1e9), rng("variants")
    b = s.begin(lab.spec)
    for _ in range(4):
        s.update(b, lab.run(L.sample_action(lab.spec, r)))
    assert sum(dropped) > 0 and np.isfinite([h["weight"] for h in b.hyps]).all()
