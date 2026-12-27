"""The stock of mechanisms is large, its halves share nothing, and the scout practises on one half only."""
import numpy as np
import torch

from swm2.investigation import memory as Y
from swm2.investigation import pool as P
from swm2.investigation import scout as K


def test_halves_are_large_and_unrelated():
    a, b = P.stock()
    assert min(len(a), len(b)) > 250
    r = np.random.default_rng(0)
    for i in r.permutation(len(b))[:40]:
        assert not any(Y.alike(b[i], t, 0.85) for t in a)                                     # one probe set, as in the stock itself
        assert P.U.size(b[i])[1] >= 2 and len(set(P._leaves(b[i]))) == P.U.size(b[i])[0] >= 2


def test_old_generator_is_small():
    """Why this module exists (ledger V19)."""
    seen = []
    for w in range(12):
        seen += [t for t in Y.mechanisms(w) if not any(Y.alike(t, q, 0.95) for q in seen)]
    assert len(seen) < 20


def test_lessons_use_the_practice_half_and_label_delayed_value(monkeypatch):
    halves = []
    true = P.pick
    monkeypatch.setattr(K.P, "pick", lambda part, key, k: halves.append(part) or true(part, key, k))
    (I, X, e), v = K.lesson(("t", 1), 48, extra=1)
    assert set(halves) == {0} and len(I) == len(v) and float(v.max()) >= 0.3 and I.shape[1] == 48


def test_named_pairs_are_judged_exactly_as_in_the_full_search():
    lib = P.pick(1, ("t", 2), 5)
    w = Y.tasks(("t", 2), 1, 48, lib, "nest2", library=lib)
    I, _ = w.inner(0)
    I = I[::9]
    g, what = w.outer(0, I)
    H, ok, pairs = K.heads(lib), K.allowed(lib), [[], [], []]
    for c, (k, slot, rest) in enumerate(what):
        q = H.index((k, slot))
        pairs[0].append(c), pairs[2].append(q)
        pairs[1].append(next(z for z, x in enumerate(K.PLACES) if ok[z, q] and x[:len(rest)] == tuple(int(v) for v in rest)))
    assert np.allclose(K.exact(w, 0, I, pairs), g, atol=1e-3)
    n = ok.sum() * len(I)                                                                    # every allowed pair once: the same maximum, so nothing is missing from the list of pairs
    c, p, q = [x.ravel() for x in np.meshgrid(np.arange(len(I)), *[np.arange(z) for z in ok.shape], indexing="ij")]
    keep = ok[p, q]
    assert keep.sum() == n and abs(K.exact(w, 0, I, (c[keep], p[keep], q[keep])).max() - g.max()) < 1e-3


def test_filters_name_allowed_pairs_and_know_their_own_memory():
    lib = P.pick(1, ("t", 3), 4)
    torch.manual_seed(0)
    net = K.Filters(len(K.heads(lib)), rank=48)
    h = K.distil(net, lib, 1200)
    assert h[-1][0] < 0.6 < h[0][0]
    found, blind = [], []
    for q in range(6):
        w = Y.tasks(("t", 3, q), 1, 48, lib, "nest2", library=lib)
        I, _ = w.inner(0)
        pr = K.propose(net, w, 0, I, 128)
        assert K.allowed(lib)[pr[1], pr[2]].all() and len(set(zip(*[x.tolist() for x in pr]))) == 128
        found.append(K.exact(w, 0, I, pr).max()), blind.append(K.exact(w, 0, I, K.random_pairs()(w, 0, I, 128)).max())
    assert np.mean(found) > np.mean(blind) + 0.3


def test_tables_and_the_fast_search_name_what_the_full_search_finds():
    lib, hit, same = P.pick(1, ("t", 4), 8), [], []
    H, ok = K.heads(lib), K.allowed(lib)
    for q in range(8):
        w = Y.tasks(("t", 4, q), 1, 48, lib, "nest2", library=lib)
        I, _ = w.inner(0)
        g, what = w.outer(0, I)
        r, other = K.quick_outer(w, 0, I)
        same.append(g[int(np.argmax(r))] > g.max() - 0.02)
        pr = K.tabled(w, 0, I, 2048)
        assert ok[pr[1], pr[2]].all() and len(pr[0]) == 2048
        hit.append(K.exact(w, 0, I, pr).max() > g.max() - 0.02)
    assert np.mean(same) == 1 and np.mean(hit) >= 0.75
