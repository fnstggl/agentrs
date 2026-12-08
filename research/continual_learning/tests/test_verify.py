"""Tests for clr.verify (RET-G). Run:
    cd research/continual_learning && taskset -c 48-55,96-103 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        OPENBLAS_NUM_THREADS=2 PYTHONPATH=src /workspace/venvs/clr/bin/python -m pytest -q tests/test_verify.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

from clr.analytic import AnalyticLearner, FeatureMap, ridge_joint
from clr.verify import (GuardedLearner, RetentionError, RetentionVerifier, StateCorruptionError, Tolerance,
                        analytic_learner_from_state, array_digest, call_route, dep_feature_map, load_state,
                        param_diff, save_state, snapshot_state, tree_digest, ulp_distance)

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------------------------------------------------
# helpers / toy models
# ---------------------------------------------------------------------------------------------------------------------
def _trained_analytic(seed=0, d=16, feats=64, n=300, bias=True, kind="rff"):
    r = np.random.default_rng(seed)
    L = AnalyticLearner(FeatureMap(kind, d, feats, seed=seed, bias=bias), 2, lam=1.0)
    X = r.standard_normal((n, d))
    L.observe(X, np.sin(X[:, :2]) + 0.1 * r.standard_normal((n, 2)))
    return L, r


class Scaled:
    """y = x * w (elementwise). `secret` is deliberately NOT in the state dict (an undeclared dependency)."""

    def __init__(self, w):
        self.w = np.asarray(w, np.float64)
        self.secret = 1.0

    def predict(self, x):
        return x * self.w * self.secret

    def state_dict(self):
        return {"w": self.w}


class MLP:
    """2-layer ReLU MLP in numpy (float64)."""

    def __init__(self, W1, b1, W2, b2):
        self.W1, self.b1, self.W2, self.b2 = W1, b1, W2, b2

    def hidden(self, x):
        return np.maximum(0.0, x @ self.W1 + self.b1)

    def predict(self, x):
        return self.hidden(x) @ self.W2 + self.b2

    def state_dict(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}


class RoutedExperts:
    """Hard-routed modular model: linear experts + nearest-centroid router with an optional acceptance radius.
    `parent` (refinement routing, theory Thm 4d): inputs the parent router accepts keep the parent's decision."""

    def __init__(self, experts, centroids, radius=None, parent=None):
        self.experts, self.centroids, self.radius, self.parent = list(experts), np.asarray(centroids), radius, parent

    def _nearest(self, x):
        d2 = ((x[:, None, :] - self.centroids[None]) ** 2).sum(-1)
        r = d2.argmin(1)
        if self.radius is not None:
            r[d2.min(1) > self.radius ** 2] = -1
        return r

    def route(self, x):
        r = self._nearest(x)
        if self.parent is not None:
            rp = self.parent.route(x)
            r = np.where(rp >= 0, rp, r)
        return r

    def predict(self, x):
        r = self.route(x)
        out = np.zeros((len(x), self.experts[0].shape[1]))
        for k, W in enumerate(self.experts):
            m = r == k
            out[m] = x[m] @ W
        return out

    def state_dict(self):
        return {"experts": list(self.experts), "centroids": self.centroids}


def router_state(model):
    return {"centroids": model.centroids, "radius": float(model.radius or -1.0),
            "parent": router_state(model.parent) if model.parent is not None else None}


def expert0_fn(model, x):
    return x @ model.experts[0]


def build_scaled(sd):
    return Scaled(sd["w"])


# ---------------------------------------------------------------------------------------------------------------------
# hashing, ulps, serialisation
# ---------------------------------------------------------------------------------------------------------------------
def test_digests_detect_single_bit_flip_and_ignore_key_order():
    a = np.random.default_rng(0).standard_normal(100)
    b = a.copy()
    b.view(np.uint64)[17] ^= np.uint64(1)                    # flip the lowest mantissa bit of one element
    assert array_digest(a) == array_digest(a.copy())
    assert array_digest(a) != array_digest(b)
    assert array_digest(a) != array_digest(a.astype(np.float32))
    assert tree_digest({"x": a, "y": 1}) == tree_digest({"y": 1, "x": a.copy()})
    assert tree_digest({"x": a}) != tree_digest({"x": b})
    assert tree_digest({"x": 1}) != tree_digest({"x": 1.0})


def test_ulp_distance():
    x = np.array([1.0, 0.0, -0.0, 1e-300, -1.0])
    y = np.array([np.nextafter(1.0, 2.0), -0.0, 0.0, 1e-300, 1.0])
    d = ulp_distance(x, y)
    assert d[0] == 1 and d[1] == 0 and d[2] == 0 and d[3] == 0 and d[4] > 1 << 60
    f = np.float32(1.0)
    assert ulp_distance(np.array([f]), np.array([np.nextafter(f, np.float32(0))]))[0] == 1
    assert ulp_distance(np.array([np.nan]), np.array([np.nan]))[0] == 0
    assert ulp_distance(np.array([np.nan]), np.array([1.0]))[0] == np.iinfo(np.int64).max


def test_save_load_roundtrip_is_bit_exact(tmp_path):
    torch = pytest.importorskip("torch")
    st = {"a": np.arange(12, dtype=np.float32).reshape(3, 4), "neg0": -0.0, "nan": float("nan"),
          "inf": float("-inf"), "tiny": 5e-324, "i": 2 ** 70, "s": "x", "none": None, "flag": True,
          "tup": (1, 2.5), "lst": [np.float32(0.1), {"deep": np.array([1, 2], np.int8)}], 3: "intkey",
          "empty": {}, "empty_l": [], "t32": torch.randn(4, 5), "tbf16": torch.randn(3, dtype=torch.bfloat16),
          "t0d": torch.tensor(3.0, dtype=torch.float64)}
    p = str(tmp_path / "s.npz")
    save_state(st, p)
    back = load_state(p)
    assert tree_digest(back) == tree_digest(st)
    assert isinstance(back["tup"], tuple) and back[3] == "intkey" and back["i"] == 2 ** 70
    assert np.signbit(back["neg0"]) and np.isnan(back["nan"])
    assert back["tbf16"].dtype == torch.bfloat16 and torch.equal(back["tbf16"], st["tbf16"])
    assert back["t0d"].shape == () and isinstance(back["lst"][0], np.float32)


def test_load_state_detects_corruption(tmp_path):
    L, _ = _trained_analytic()
    p = str(tmp_path / "s.npz")
    save_state(L.state_dict(), p)
    raw = bytearray(open(p, "rb").read())
    S = L.state_dict()["stats"]["S"]
    off = bytes(raw).find(S.tobytes()[:64])
    assert off > 0
    raw[off + 5] ^= 0x01                                     # one bit flip inside the S payload
    open(p, "wb").write(bytes(raw))
    with pytest.raises(StateCorruptionError):                # caught by the whole-file sidecar digest
        load_state(p)
    os.remove(p + ".sha256")
    with pytest.raises(StateCorruptionError):                # without the sidecar: zip CRC32 of the member
        load_state(p)
    # coherent re-pack with the old metadata: only the per-array sha256 can catch it
    save_state(L.state_dict(), p)
    os.remove(p + ".sha256")
    with np.load(p, allow_pickle=False) as z:
        members = {k: z[k] for k in z.files}
    ref = next(k for k, v in members.items() if v.shape == S.shape)
    members[ref] = members[ref].copy()
    members[ref][0, 0] = np.nextafter(members[ref][0, 0], np.inf)
    np.savez(p, **members)
    with pytest.raises(StateCorruptionError, match="digest mismatch"):
        load_state(p)


# ---------------------------------------------------------------------------------------------------------------------
# verifier: in-process
# ---------------------------------------------------------------------------------------------------------------------
def test_frozen_model_is_retained_bitwise():
    L, r = _trained_analytic()
    ver = RetentionVerifier()
    ver.register("p", L, r.standard_normal((50, 16)), extra_deps={"fmap": dep_feature_map})
    for _ in range(3):                                        # repeated evaluation, no update
        rep = ver.verify(L)
        c = rep.check("p")
        assert c.status == "BITWISE" and c.verdict == "RETAINED" and c.n_bitwise_equal == 50
        assert rep.closure_ok and c.max_ulp == 0


def test_update_detected_and_changed_dependency_named():
    L, r = _trained_analytic()
    ver = RetentionVerifier()
    ver.register("p", L, r.standard_normal((50, 16)), extra_deps={"fmap": dep_feature_map})
    L.observe(r.standard_normal((20, 16)), r.standard_normal((20, 2)))
    c = ver.verify(L).check("p")
    assert c.status == "FAIL" and c.verdict == "FAIL" and c.n_bitwise_equal == 0
    assert set(c.dep_changes) == {"params"}
    assert set(c.dep_changes["params"]) == {"stats.S", "stats.B", "stats.n"}
    assert c.max_abs > 0


def test_undeclared_dependency_is_flagged_as_closure_violation():
    m = Scaled(np.ones(4))
    ver = RetentionVerifier()
    ver.register("p", m, np.random.default_rng(0).standard_normal((10, 4)))
    m.secret = 2.0                                           # state outside the declared closure changes
    c = ver.verify(m).check("p")
    assert c.verdict == "VIOLATION_WITH_UNCHANGED_CLOSURE"


def test_tolerance_mode():
    m = Scaled(np.full(4, 0.3))
    ver = RetentionVerifier()
    X = np.random.default_rng(1).standard_normal((10, 4))
    ver.register("p", m, X, tolerance=Tolerance(max_ulp=4))
    m.w = np.nextafter(m.w, np.inf)                           # 1-ulp parameter change
    c = ver.verify(m).check("p")
    assert c.status == "WITHIN_TOL" and c.verdict == "RETAINED_ON_PROBES_ONLY" and c.max_ulp <= 4
    m.w = m.w + 1e-3
    assert ver.verify(m).check("p").status == "FAIL"


def test_param_keys_restrict_the_closure():
    m = RoutedExperts([np.eye(3), np.eye(3)], np.zeros((1, 3)))
    ver = RetentionVerifier()
    ver.register("e0", m, np.ones((4, 3)), fn=expert0_fn, param_keys=["experts[0]"])
    m.experts[1] = 2 * np.eye(3)                              # outside the declared closure
    c = ver.verify(m).check("e0")
    assert c.verdict == "RETAINED" and not c.dep_changes


def test_bundle_roundtrip_and_reference_corruption(tmp_path):
    L, r = _trained_analytic()
    ver = RetentionVerifier()
    ver.register("p", L, r.standard_normal((30, 16)), extra_deps={"fmap": dep_feature_map}, domain="test")
    d = str(tmp_path / "bundle")
    ver.save(d)
    v2 = RetentionVerifier.load(d)
    assert v2.verify(L).check("p").verdict == "RETAINED"
    Y = np.load(os.path.join(d, "c0.reference.npy"))
    Y[3, 1] = np.nextafter(Y[3, 1], np.inf)
    np.save(os.path.join(d, "c0.reference.npy"), Y)
    with pytest.raises(StateCorruptionError):
        RetentionVerifier.load(d)


# ---------------------------------------------------------------------------------------------------------------------
# verifier: fresh process (DIRECTIVE §16)
# ---------------------------------------------------------------------------------------------------------------------
def test_fresh_process_bitwise(tmp_path):
    L, r = _trained_analytic()
    ver = RetentionVerifier()
    ver.register("p", L, r.standard_normal((40, 16)), extra_deps={"fmap": dep_feature_map})
    p = str(tmp_path / "s.npz")
    save_state(L.state_dict(), p)
    rep = ver.verify_fresh_process(p, analytic_learner_from_state)
    c = rep.check("p")
    assert rep.mode == "fresh-process" and rep.pid != os.getpid()
    assert c.status == "BITWISE" and c.verdict == "RETAINED", rep.summary()


def test_fresh_process_reports_environment_change(tmp_path):
    L, r = _trained_analytic()
    ver = RetentionVerifier()
    ver.register("p", L, r.standard_normal((40, 16)))
    p = str(tmp_path / "s.npz")
    save_state(L.state_dict(), p)
    other = "1" if os.environ.get("OPENBLAS_NUM_THREADS", "") != "1" else "2"
    rep = ver.verify_fresh_process(p, analytic_learner_from_state, env={"OPENBLAS_NUM_THREADS": other})
    ch = rep.check("p").dep_changes
    assert "env" in ch and any("OPENBLAS_NUM_THREADS" in s for s in ch["env"])
    assert "params" not in ch


def test_fresh_process_custom_factory_and_detects_tampered_state(tmp_path):
    m = Scaled(np.linspace(0.1, 1.0, 4))
    ver = RetentionVerifier()
    ver.register("p", m, np.random.default_rng(2).standard_normal((8, 4)))
    p = str(tmp_path / "s.npz")
    save_state(m.state_dict(), p)
    rep = ver.verify_fresh_process(p, "test_verify:build_scaled", extra_pythonpath=[TESTS_DIR])
    assert rep.check("p").verdict == "RETAINED"
    save_state({"w": m.w * 1.5}, p)                           # a different checkpoint under the same name
    rep = ver.verify_fresh_process(p, "test_verify:build_scaled", extra_pythonpath=[TESTS_DIR])
    c = rep.check("p")
    assert c.verdict == "FAIL" and c.dep_changes["params"] == ["w"]


# ---------------------------------------------------------------------------------------------------------------------
# update gate
# ---------------------------------------------------------------------------------------------------------------------
def test_guarded_learner_rolls_back_destructive_updates():
    r = np.random.default_rng(3)
    d, k = 32, 8
    L = AnalyticLearner(FeatureMap("identity", d, d, bias=False), 2, lam=0.5)
    X1 = np.zeros((100, d))
    X1[:, :k] = r.standard_normal((100, k))
    L.observe(X1, r.standard_normal((100, 2)))
    ver = RetentionVerifier()
    ver.register("task1", L, X1[:40], param_keys=["stats", "fmap"])
    g = GuardedLearner(L, ver, policy="rollback")
    X2 = np.zeros((50, d))
    X2[:, k:2 * k] = r.standard_normal((50, k))
    assert g.observe(X2, r.standard_normal((50, 2))) is True          # support-disjoint: committed
    before = tree_digest(snapshot_state(L.state_dict()))
    assert g.observe(r.standard_normal((50, d)), r.standard_normal((50, 2))) is False   # overlaps task 1: rejected
    assert tree_digest(L.state_dict()) == before and g.n_rejected == 1
    np.testing.assert_array_equal(g.predict(X1[:40]), ver.computations["task1"].reference)
    g2 = GuardedLearner(L, ver, policy="raise")
    with pytest.raises(RetentionError):
        g2.observe(r.standard_normal((50, d)), r.standard_normal((50, 2)))


# ---------------------------------------------------------------------------------------------------------------------
# theorems (theory/RETENTION_GUARANTEES.md) checked numerically
# ---------------------------------------------------------------------------------------------------------------------
def test_thm2_dense_nullspace_is_tolerance_exact_support_disjoint_is_bitwise():
    r = np.random.default_rng(4)
    din, h, dout, n = 20, 64, 3, 8                           # n < din + 1: non-trivial null space in both layers
    m = MLP(r.standard_normal((din, h)) / np.sqrt(din), 0.1 * r.standard_normal(h),
            r.standard_normal((h, dout)) / 8, np.zeros(dout))
    Xp = r.standard_normal((n, din))
    ver = RetentionVerifier()
    ver.register("dense", m, Xp, tolerance=Tolerance(atol=1e-12))

    def nullproj(A):
        _, s, vt = np.linalg.svd(A, full_matrices=True)
        N = vt[(s > s.max() * 1e-12).sum():].T
        return N @ N.T

    A1 = np.hstack([Xp, np.ones((n, 1))])
    A2 = np.hstack([m.hidden(Xp), np.ones((n, 1))])
    D1 = nullproj(A1) @ r.standard_normal((din + 1, h)) * 0.1
    D2 = nullproj(A2) @ r.standard_normal((h + 1, dout)) * 0.1
    m.W1, m.b1 = m.W1 + D1[:din], m.b1 + D1[din]
    m.W2, m.b2 = m.W2 + D2[:h], m.b2 + D2[h]
    c = ver.verify(m).check("dense")
    assert c.status in ("WITHIN_TOL", "BITWISE") and c.max_abs < 1e-12
    assert np.abs(D1).max() > 1e-3                           # the update is not trivially zero
    # support-disjoint ("coordinate null space"): change only weights multiplying exact zeros on the probes
    m2 = MLP(r.standard_normal((din, h)) / np.sqrt(din), -0.5 + 0.1 * r.standard_normal(h),
             r.standard_normal((h, dout)) / 8, np.zeros(dout))
    Xq = r.standard_normal((n, din))
    Xq[:, 15:] = 0.0
    v2 = RetentionVerifier()
    v2.register("sparse", m2, Xq)
    dead = np.flatnonzero((m2.hidden(Xq) == 0).all(axis=0))
    W1, W2 = m2.W1.copy(), m2.W2.copy()
    W1[15:] += r.standard_normal((din - 15, h))
    W2[dead] += r.standard_normal((len(dead), dout))
    m2.W1, m2.W2 = W1, W2
    c2 = v2.verify(m2).check("sparse")
    assert len(dead) > 0
    assert c2.status == "BITWISE" and c2.verdict == "RETAINED_ON_PROBES_ONLY"


def test_prop3c_disjoint_support_ridge_is_bitwise_shared_bias_is_not():
    r = np.random.default_rng(5)
    d, k = 48, 12
    res = {}
    for bias in (False, True):
        L = AnalyticLearner(FeatureMap("identity", d, d, bias=bias), 3, lam=0.5)
        X1 = np.zeros((150, d))
        X1[:, :k] = r.standard_normal((150, k))
        L.observe(X1, r.standard_normal((150, 3)))
        ver = RetentionVerifier()
        ver.register("t1", L, X1[:60])
        X2 = np.zeros((150, d))
        X2[:, k:2 * k] = r.standard_normal((150, k))
        L.observe(X2, r.standard_normal((150, 3)) + 4.0)
        res[bias] = ver.verify(L).check("t1").status
    assert res[False] == "BITWISE" and res[True] == "FAIL"


def test_thm3_joint_equivalence_does_not_imply_task_retention():
    """Two tasks on the same inputs with opposite targets: the incremental learner equals joint ridge, and task 1
    is nonetheless forgotten (necessarily: no function of x fits both)."""
    r = np.random.default_rng(6)
    x = r.uniform(1, 2, (100, 1))
    L = AnalyticLearner(FeatureMap("identity", 1, 1, bias=False), 1, lam=1e-3)
    L.observe(x, x)
    mse1_before = float(((L.predict(x) - x) ** 2).mean())
    L.observe(x, -x)
    W_joint = ridge_joint(np.vstack([x, x]), np.vstack([x, -x]), 1e-3)
    assert np.allclose(L.stats.W, W_joint, rtol=0, atol=1e-12)
    mse1_after = float(((L.predict(x) - x) ** 2).mean())
    assert mse1_before < 1e-6 and mse1_after > 1.0


def test_thm4_frozen_expert_not_retained_end_to_end_unless_router_protected():
    r = np.random.default_rng(7)
    d = 6
    mu1, mu2 = np.zeros(d), np.full(d, 0.8)                   # overlapping task distributions
    W0, W1 = r.standard_normal((d, 2)), r.standard_normal((d, 2))
    X1 = mu1 + r.standard_normal((200, d))
    m = RoutedExperts([W0], mu1[None])
    ver = RetentionVerifier()
    ver.register("expert0", m, X1, fn=expert0_fn, param_keys=["experts[0]"])
    ver.register("e2e", m, X1, param_keys=["experts[0]"], extra_deps={"router": router_state})
    ver.register("route", m, X1, fn=call_route, extra_deps={"router": router_state})
    # learn task 2: new expert + re-fit router (new centroid); expert 0 is bit-frozen
    m.experts.append(W1)
    m.centroids = np.vstack([mu1, mu2])
    rep = ver.verify(m)
    assert rep.check("expert0").verdict == "RETAINED"
    assert param_diff({"e0": W0}, {"e0": m.experts[0]}).identical
    e2e = rep.check("e2e")
    assert e2e.status == "FAIL" and "extra:router" in e2e.dep_changes and "params" not in e2e.dep_changes
    assert 0 < e2e.n_bitwise_equal < 200                    # some task-1 inputs were re-routed
    # refinement routing (Thm 4d): the frozen old router keeps every input it accepts
    old = RoutedExperts([W0], mu1[None], radius=3.0)
    acc = X1[old.route(X1) == 0]
    v2 = RetentionVerifier()
    v2.register("e2e_accepted", old, acc)
    new = RoutedExperts([W0, W1], np.vstack([mu1, mu2]), parent=old)
    c = v2.verify(new).check("e2e_accepted")
    assert c.status == "BITWISE", c.line()


def test_paramdiff():
    a = {"w": np.zeros((3, 3)), "b": np.ones(3), "gone": np.ones(2), "k": 3, "t": np.ones(2, np.float32),
         "s": np.ones(4)}
    b = {"w": np.zeros((3, 3)), "b": np.ones(3), "new": np.ones(5), "k": 4, "t": np.ones(2, np.float64),
         "s": np.ones(5)}
    b["w"][1, 2] = 1.0
    pd = param_diff(a, b)
    st = {e.key: e for e in pd.entries}
    assert st["w"].status == "changed" and st["w"].n_changed == 1 and st["w"].max_abs == 1.0
    assert st["b"].status == "same" and st["gone"].status == "removed" and st["new"].status == "added"
    assert st["k"].status == "changed" and st["t"].status == "dtype" and st["s"].status == "shape"
    assert not pd.identical and "w" in pd.table()


def test_paramdiff_on_torch_modules(tmp_path):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.LayerNorm(8), torch.nn.Linear(8, 2))
    before = snapshot_state(net.state_dict())
    with torch.no_grad():
        net[2].weight[0, 0] += 0.5
    pd = param_diff(before, net)
    assert [e.key for e in pd.changed] == ["2.weight"] and pd.changed[0].n_changed == 1
    p1, p2 = str(tmp_path / "a.npz"), str(tmp_path / "b.npz")
    save_state(before, p1)
    save_state(net.state_dict(), p2)
    assert [e.key for e in param_diff(p1, p2).changed] == ["2.weight"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
