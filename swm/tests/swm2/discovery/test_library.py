"""A library of specialists: the table names the speaker, evidence picks the member that made the data, and one member alone behaves like the plain learner."""
import numpy as np
import torch

from swm2.discovery import episodes as EP
from swm2.discovery import library as LB
from swm2.discovery import neural as N


def worlds(n=4, fam="power"):
    r = [EP.episode(("unit", fam, i, "library", 0), K=5, Q=2)[0] for i in range(n)]
    return EP.groups([x for x in r if x is not None])


def member(seed, kind="law"):
    return N.Learner(kind, B=10, mem=4, width=16, seed=seed)


def test_alone_equals_plain():
    G, m = worlds(), member(0)
    L = LB.Library([m], ["a"])
    assert np.allclose(N.curves(L, G)[1], N.curves(m, G)[1], atol=1e-5)
    assert np.allclose(N.futures(L, G, (1, 5))[1], N.futures(m, G, (1, 5))[1], atol=1e-4)


def test_table_carries_the_speaker_and_rollout_follows_it():
    G, a, b = worlds(3), member(0), member(1)
    L, g = LB.Library([a, b], ["a", "b"]), next(iter(G.values()))
    x = N.batch(g, np.arange(len(g["n"])))
    for j, m in enumerate((a, b)):
        c, s, _ = m.adapt(x["runs"], x["dt"], [5])[5]
        t = L.wide(c * s.view(-1, 1, 1, 1), j)
        assert set(L.speaks(t).tolist()) == {j}
        q = {k: v[:, 0, 0] for k, v in x["q"].items()}
        plan = {"y0": q["y"][:, 0], "x0": q["x"][:, 0], **{k: q[k] for k in ("u", "on", "cl", "adj", "pres")}}
        p, r = L.rollout(t, plan, 6, 0.05), m.rollout(c * s.view(-1, 1, 1, 1), plan, 6, 0.05)
        assert all(np.allclose(u, v, atol=1e-5) for u, v in zip(p, r) if v is not None)


def test_evidence_uses_only_runs_so_far():
    G, L = worlds(3), LB.Library([member(0), member(1)], ["a", "b"])
    g = next(iter(G.values()))
    x = N.batch(g, np.arange(len(g["n"])))
    e = L.evidence(x["runs"], x["dt"], [2, 5])
    y = {k: v.clone() for k, v in x["runs"].items()}
    y["y"][:, 2:] *= 3
    f = L.evidence(y, x["dt"], [2, 5])
    assert torch.allclose(e[0], f[0]) and not torch.allclose(e[1], f[1])


def test_members_of_the_other_kind_never_speak():
    G, L = worlds(2), LB.Library([member(0), member(1), member(2)], ["a", "b", "c"], [None, "lvl", "kin"])
    g = next(iter(G.values()))
    x = N.batch(g, np.arange(len(g["n"])))
    L.adapt(x["runs"], x["dt"])
    assert 1 not in L.pick.unique().tolist()


def test_groups_found_without_names():
    r = np.random.default_rng(0)
    c = np.eye(3)[np.repeat(np.arange(3), 30)] + 0.05 * r.normal(size=(90, 3))
    a = LB.group(c, 3, r)[1]
    assert all(len(set(a[i * 30:(i + 1) * 30])) == 1 for i in range(3)) and len(set(a)) == 3


def test_weights_of_old_runs_are_those_of_the_shared_start():
    G, m = worlds(3), member(0, "whole")
    L, g = LB.Library([m, member(1, "whole")], ["a", "b"]), next(iter(G.values()))
    x = N.batch(g, np.arange(len(g["n"])))
    a = L.counted(x["runs"], x["dt"], [0, 1, 3, 5])
    for i, k in ((1, 1), (2, 3), (3, 5)):
        m.adapt({q: v[:, :k] for q, v in x["runs"].items()}, x["dt"], [k])
        assert torch.allclose(a[i, :, :k], m.fast.counted) and float(a[i, :, k:].abs().sum()) == 0
