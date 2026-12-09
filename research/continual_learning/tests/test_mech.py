"""Tests for clr.mech (RES-E): exact NIG algebra, run-length predictive, structure search, label-free versioning
(change, recurrence, null robustness), persistence, identification checks."""
import numpy as np
import pytest

from clr.bench._common import TanhNet
from clr.mech import FreshTracker, MechLearner, NIG
from clr.mech.features import FeatureBank, Standardizer
from clr.mech.identify import identification_report
from clr.mech.labelled import LabelledMechLearner
from clr.mech.structure import select_parents


def _stream(rng, fs, regimes, n_per, d=3, noise=0.05, batch=16, tnoise=None):
    X, Y, lab = [], [], []
    for r in regimes:
        x = rng.standard_normal((n_per, d))
        y = np.concatenate([f(x) for f in fs[r]], 1)
        if tnoise is not None:
            y = y + rng.standard_t(tnoise, y.shape) * noise / np.sqrt(tnoise / (tnoise - 2))
        else:
            y = y + noise * rng.standard_normal(y.shape)
        X.append(x)
        Y.append(y)
        lab += [r] * n_per
    X, Y = np.concatenate(X), np.concatenate(Y)
    return [{"x": X[s:s + batch], "y": Y[s:s + batch]} for s in range(0, len(X), batch)], np.array(lab)


def test_nig_streaming_equals_batch_and_merge():
    rng = np.random.default_rng(0)
    Phi = rng.standard_normal((200, 7))
    y = Phi @ rng.standard_normal(7) + 0.1 * rng.standard_normal(200)
    a = NIG(7, 0.1, 2.0, 0.05)
    for s in range(0, 200, 13):
        a.add(Phi[s:s + 13], y[s:s + 13])
    b = NIG(7, 0.1, 2.0, 0.05).add(Phi, y)
    assert np.allclose(a.G, b.G) and np.allclose(a.h, b.h) and abs(a.lml() - b.lml()) < 1e-8
    c = NIG(7, 0.1, 2.0, 0.05).add(Phi[:80], y[:80]).merged(NIG(7, 0.1, 2.0, 0.05).add(Phi[80:], y[80:]))
    assert abs(c.lml() - b.lml()) < 1e-8
    d = b.copy().sub(Phi[80:], y[80:])
    assert abs(d.lml() - NIG(7, 0.1, 2.0, 0.05).add(Phi[:80], y[:80]).lml()) < 1e-7


def test_fresh_tracker_chain_rule_equals_block_evidence():
    """sum of the prequential log predictives of the run started at row 0 == exact block log evidence."""
    rng = np.random.default_rng(1)
    Phi = rng.standard_normal((40, 5))
    y = Phi @ rng.standard_normal(5) + 0.2 * rng.standard_normal(40)
    tr = FreshTracker(5, 0.5, 3.0, 0.1)
    run0 = 0.0
    run10 = 0.0
    for i in range(40):
        lp = tr.step(Phi[i], y[i])
        run0 += lp[0]
        if i >= 10:
            run10 += lp[10]
    assert abs(run0 - NIG(5, 0.5, 3.0, 0.1).add(Phi, y).lml()) < 1e-7
    assert abs(run10 - NIG(5, 0.5, 3.0, 0.1).add(Phi[10:], y[10:]).lml()) < 1e-7
    tr.drop(5)
    assert len(tr) == 35


def test_structure_recovers_sparse_parents():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((600, 6))
    y = np.tanh(1.5 * X[:, 0]) + 0.8 * np.sin(X[:, 2]) * X[:, 0] + 0.05 * rng.standard_normal(600)
    std = Standardizer()
    std.fit(X)
    fb = FeatureBank(48, 1.5, 0)
    res = select_parents(fb, std(X), y, list(range(6)), 1e-2, 3.0, 3 * 0.01 * np.var(y))
    assert set(res["P"]) == {0, 2}


def test_change_recurrence_and_no_duplicates():
    rng = np.random.default_rng(3)
    fs = {r: [TanhNet(rng, 3, 1, 32, 1.5)] for r in "AB"}
    events, lab = _stream(rng, fs, "ABA", 480)
    L = MechLearner(3, 1)
    for e in events:
        L.observe(e["x"], e["y"], task_id=123)        # task ids are ignored
    L.end_task(0)                                        # no-op
    kinds = [e["kind"] for e in L.events]
    assert kinds.count("spawn") == 1 and kinds.count("switch") == 1, kinds
    assert L.n_modules("confirmed") == 2
    sw = [e for e in L.events if e["kind"] == "switch"][0]
    assert 960 <= sw["t"] <= 960 + 48                   # recurrence detected within 3 events, re-activated


def test_null_heavy_tails_no_false_spawn():
    rng = np.random.default_rng(4)
    fs = {"A": [TanhNet(rng, 3, 1, 32, 1.5), TanhNet(rng, 3, 1, 32, 1.5)]}
    events, _ = _stream(rng, fs, "A", 1500, noise=0.2, tnoise=2.5)
    L = MechLearner(3, 2)
    for e in events:
        L.observe(e["x"], e["y"])
    assert L.counts["spawn"] == 0 and L.counts["switch"] == 0


def test_persistence_roundtrip_bitwise(tmp_path):
    from clr.verify import load_state, save_state
    rng = np.random.default_rng(5)
    fs = {r: [TanhNet(rng, 3, 1, 32, 1.5)] for r in "AB"}
    events, _ = _stream(rng, fs, "AB", 320)
    L = MechLearner(3, 1)
    for e in events:
        L.observe(e["x"], e["y"])
    q = rng.standard_normal((50, 3))
    p0 = L.predict(q)
    path = str(tmp_path / "s.npz")
    save_state(L.state_dict(), path)
    L2 = MechLearner(3, 1)
    L2.load_state_dict(load_state(path))
    assert np.array_equal(p0, L2.predict(q))


def test_context_association_learned():
    """Two outputs, two context chunks; output j's mechanism is announced (noisily) by chunk j only."""
    rng = np.random.default_rng(6)
    f = [[TanhNet(rng, 2, 1, 32, 1.5) for _ in range(2)] for _ in range(2)]   # f[j][k]
    mu = np.array([[1.0, 0.0], [-1.0, 0.0]])
    events = []
    ks = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 0), (1, 1), (0, 1), (1, 0)] * 2
    for (k0, k1) in ks:
        x = rng.standard_normal((160, 2))
        c0 = mu[k0] + 0.2 * rng.standard_normal((160, 2))
        c1 = mu[k1] + 0.2 * rng.standard_normal((160, 2))
        y = np.concatenate([f[0][k0](x), f[1][k1](x)], 1) + 0.03 * rng.standard_normal((160, 2))
        X = np.concatenate([x, c0, c1], 1)
        events += [{"x": X[s:s + 16], "y": y[s:s + 16]} for s in range(0, 160, 16)]
    L = MechLearner(6, 2, layout={"inputs": [0, 1], "ctx_chunks": [[2, 3], [4, 5]]}, ctx_every=128)
    for e in events:
        L.observe(e["x"], e["y"])
    assert [st.ctx_chunk for st in L.out] == [0, 1]


def test_identification_flags_hidden_common_cause():
    rng = np.random.default_rng(7)
    n = 1500
    X = rng.standard_normal((n, 3))
    h = rng.standard_normal(n)                     # hidden common cause of both outputs
    y0 = np.tanh(X[:, 0]) + 0.5 * h + 0.05 * rng.standard_normal(n)
    y1 = 0.7 * X[:, 1] + 0.5 * h + 0.05 * rng.standard_normal(n)
    Y = np.stack([y0, y1], 1)
    L = MechLearner(3, 2)
    for s in range(0, n, 16):
        L.observe(X[s:s + 16], Y[s:s + 16])
    rep = identification_report(L, [0, 1], [2])
    assert rep["versions"] and not all(v["C2_pass"] for v in rep["versions"])
    Y2 = np.stack([np.tanh(X[:, 0]) + 0.05 * rng.standard_normal(n), 0.7 * X[:, 1] + 0.05 * rng.standard_normal(n)],
                  1)
    L2 = MechLearner(3, 2)
    for s in range(0, n, 16):
        L2.observe(X[s:s + 16], Y2[s:s + 16])
    rep2 = identification_report(L2, [0, 1], [2])
    assert all(v["C2_pass"] for v in rep2["versions"])


def test_labelled_learner_keys():
    rng = np.random.default_rng(8)
    fs = [TanhNet(rng, 2, 1, 32, 1.5) for _ in range(2)]
    X = rng.standard_normal((400, 2))
    k = rng.integers(0, 2, 400)
    ids = np.eye(2)[k]
    y = np.where(k == 0, fs[0](X)[:, 0], fs[1](X)[:, 0])[:, None]
    L = LabelledMechLearner(4, 1, parents=[(0, 1)], inputs=[0, 1], id_chunks=[[2, 3]])
    Xf = np.concatenate([X, ids], 1)
    for s in range(0, 400, 20):
        L.observe(Xf[s:s + 20], y[s:s + 20])
    p = L.predict(Xf)
    assert np.mean((p - y) ** 2) < 0.05
