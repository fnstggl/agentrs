"""R8 engineering tests: evalx v1.5 integer canaries, image families E-B13 / E-B14 / E-B15, vision learners.

Run: PYTHONPATH=src OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider tests/test_r8_vision.py

Covered: integer-safe canaries (uint8 bounds, bool, int16) and the unchanged v1.4 float path; family contracts
(check_episode, uint8 / float32 events, determinism, leakage audit, E-B13 / E-B15 identical selection, E-B14
transforms and recurrences); vision learners: bitwise restart (save -> fresh learner -> load -> identical predictions
AND identical continued training), byte constancy of fixed-budget arms, function-preserving widening, frozen old
progressive columns, one-task sanity vs joint, RanPAC exactness (order invariance = joint ridge) and restart;
uint8 episodes through the evaluator (learner child process, persistence, canaries).
Dataset-backed tests skip when the local caches (data/, gitignored) are absent.
"""
import os

import numpy as np
import pytest
import torch

from clr.evalx import leakage

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
HAVE_CIFAR = os.path.exists(os.path.join(DATA, "cifar100.npz"))
HAVE_MNIST = os.path.exists(os.path.join(DATA, "mnist.npz"))
HAVE_CLIP = os.path.exists(os.path.join(DATA, "clip_vitb32_cifar100.npz"))


# =====================================================================================================================
# evalx v1.5: canaries
# =====================================================================================================================
def _v14_make_canaries(rng, pool_x, kind, n_classes, y_pool, n):
    """Frozen copy of the v1.4 function (float path must stay identical)."""
    idx = rng.integers(0, len(pool_x), n)
    x = np.asarray(pool_x[idx], dtype=np.float64)
    sd = np.asarray(pool_x, dtype=np.float64).std(axis=0) + 1e-12
    x = x + 1e-3 * sd * rng.standard_normal(x.shape)
    if kind == "classification":
        y = rng.integers(0, n_classes, n)
    else:
        yp = np.asarray(y_pool, np.float64).reshape(len(y_pool), -1)
        y = yp.mean(0) + yp.std(0) * rng.standard_normal((n, yp.shape[1]))
        y = y.reshape((n,) + tuple(np.asarray(y_pool).shape[1:]))
    return x.astype(np.asarray(pool_x).dtype), y


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_canary_float_path_unchanged(dtype, kind):
    pool = np.random.default_rng(0).standard_normal((50, 7)).astype(dtype)
    yp = np.random.default_rng(1).integers(0, 4, 50) if kind == "classification" else \
        np.random.default_rng(1).standard_normal((50, 2))
    a = leakage.make_canaries(np.random.default_rng(5), pool, kind, 4, yp, 16)
    b = _v14_make_canaries(np.random.default_rng(5), pool, kind, 4, yp, 16)
    assert a[0].dtype == b[0].dtype and np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_canary_uint8_integer_safe():
    rng = np.random.default_rng(0)
    pool = rng.integers(0, 256, (40, 3072)).astype(np.uint8)
    pool[:5] = 0
    pool[5:10] = 255
    x, y = leakage.make_canaries(np.random.default_rng(3), pool, "classification", 100, np.zeros(40, int), 200)
    assert x.dtype == np.uint8 and x.shape == (200, 3072) and y.shape == (200,) and y.max() < 100
    # every canary is one pool row with exactly CANARY_INT_CELLS entries moved by exactly one step
    for row in x:
        d = np.abs(pool.astype(int) - row.astype(int))
        j = int(np.argmin((d > 0).sum(1)))
        assert (d[j] > 0).sum() == leakage.CANARY_INT_CELLS and d[j].max() == 1
    # rows at the dtype bounds stay in range (no wrap-around)
    x2, _ = leakage.make_canaries(np.random.default_rng(4), pool[:10], "classification", 10, np.zeros(10, int), 50)
    for row in x2:
        d = np.abs(pool[:10].astype(int) - row.astype(int))
        assert d.min(axis=1).min() == 0 and np.sort((d > 0).sum(1))[0] == leakage.CANARY_INT_CELLS
        assert d[np.argmin((d > 0).sum(1))].max() == 1


def test_canary_bool_and_int16():
    pool = np.random.default_rng(0).integers(0, 2, (20, 30)).astype(bool)
    x, _ = leakage.make_canaries(np.random.default_rng(1), pool, "classification", 2, np.zeros(20, int), 10)
    assert x.dtype == np.bool_
    assert min(int((pool != r).sum(1).min()) for r in x) == leakage.CANARY_INT_CELLS
    p16 = np.full((5, 9), np.iinfo(np.int16).max, np.int16)
    x16, _ = leakage.make_canaries(np.random.default_rng(2), p16, "regression", 0, np.zeros((5, 1)), 4)
    assert x16.dtype == np.int16 and (x16 <= np.iinfo(np.int16).max).all()
    assert ((p16[0].astype(int) - x16.astype(int)) == 1).sum(1).tolist() == [leakage.CANARY_INT_CELLS] * 4


# =====================================================================================================================
# Families
# =====================================================================================================================
TINY = {"E-B13": dict(n_tasks=2, classes_per_task=5, train_per_class=20, n_anchor_per_class=2,
                      n_sealed_per_class=6),
        "E-B14": dict(n_tasks=6, n_train=40, n_eval=10, n_anchor=4, recur_period=3),
        "E-B15": dict(n_tasks=2, classes_per_task=5, train_per_class=20, n_anchor_per_class=2,
                      n_sealed_per_class=6)}
NEED = {"E-B13": HAVE_CIFAR, "E-B14": HAVE_MNIST, "E-B15": HAVE_CIFAR and HAVE_CLIP}


@pytest.mark.parametrize("fam", ["E-B13", "E-B14", "E-B15"])
def test_family_contract(fam):
    if not NEED[fam]:
        pytest.skip("dataset cache absent")
    from clr.bench import FAMILIES, check_episode
    ep = FAMILIES[fam].make(TINY[fam], 3)
    assert ep.seed_role == "dev"
    assert check_episode(ep) == []
    want = np.float32 if fam == "E-B15" else np.uint8
    for e in ep.train_events:
        assert set(e) == {"x", "y"} and e["x"].dtype == want and e["y"].dtype == np.int64
    for c in ep.capabilities:
        for name, (x, y) in c.splits.items():
            assert x.dtype == want and len(x) == len(y) > 0
    rep = leakage.audit_episode(ep)
    assert not rep["overlap_flag"] and not rep["surrogate_flag"] and rep["segment_constant_x_columns"] == []
    b = FAMILIES[fam].make(TINY[fam], 3)
    c = FAMILIES[fam].make(TINY[fam], 4)
    assert ep.fingerprint() == b.fingerprint() != c.fingerprint()


@pytest.mark.skipif(not HAVE_CIFAR, reason="dataset cache absent")
def test_eb13_tasks_classes_and_eval_pool():
    from clr.bench import FAMILIES
    ep = FAMILIES["E-B13"].make(TINY["E-B13"], 7)
    tc = ep.protocol["task_classes"]
    assert len(tc) == 2 and all(len(t) == 5 for t in tc) and not set(tc[0]) & set(tc[1])
    for k, c in enumerate(ep.capabilities):
        assert set(np.unique(c.splits["sealed"][1])) <= set(tc[k])
        assert c.private["eval_pool"] == "val"
    ys = np.concatenate([e["y"] for e in ep.train_events[:len(ep.train_events) // 2]])
    assert set(np.unique(ys)) == set(tc[0])
    assert ep.protocol["eval_pool"] == "val"


@pytest.mark.skipif(not (HAVE_CIFAR and HAVE_CLIP), reason="dataset / feature cache absent")
def test_eb15_same_selection_as_eb13():
    from clr.bench import FAMILIES
    a = FAMILIES["E-B13"].make(TINY["E-B13"], 9)
    b = FAMILIES["E-B15"].make(TINY["E-B15"], 9)
    assert a.boundaries == b.boundaries and len(a.train_events) == len(b.train_events)
    for ea, eb in zip(a.train_events, b.train_events):
        assert np.array_equal(ea["y"], eb["y"]) and eb["x"].shape[1] == 512
    for ca, cb in zip(a.capabilities, b.capabilities):
        for s in ca.splits:
            assert np.array_equal(ca.splits[s][1], cb.splits[s][1])


@pytest.mark.skipif(not HAVE_MNIST, reason="dataset cache absent")
def test_eb14_transforms_and_recurrence():
    from clr.bench import FAMILIES
    from clr.bench import _imagedata as D
    ep = FAMILIES["E-B14"].make(TINY["E-B14"], 2)
    assert ep.protocol["recurrences"] and all(t % 3 == 0 for t, _ in ep.protocol["recurrences"])
    perms = ep.private["permutations"]
    val = D.load("mnist")["x_val"]
    rows = {r.tobytes() for r in val}
    # task 0 is a permutation: undoing it maps every sealed input back onto a validation digit
    p = perms[0].astype(np.int64)
    inv = np.argsort(p)
    x0 = ep.capabilities[0].splits["sealed"][0]
    assert all(r[inv].tobytes() in rows for r in x0)
    rec = {c.private["task_index"]: c.private for c in ep.capabilities}
    for t, s in ep.protocol["recurrences"]:
        assert rec[t]["recurrence"] and rec[t]["recurrence_of"] == s
    rot = FAMILIES["E-B14"].make({**TINY["E-B14"], "transform": "rotate", "recur_period": 0}, 2)
    assert all(k == "rotate" for k in rot.private["kinds"])
    from clr.bench import check_episode
    assert check_episode(rot) == []


# =====================================================================================================================
# Vision learners
# =====================================================================================================================
PS = {"in_dim": 3 * 8 * 8, "out_dim": 6, "kind": "classification"}
BASE = dict(x_shape=[3, 8, 8], widths=[8, 16], optimizer="sgd", lr=0.05, momentum=0.9)


def _data(seed, n_per, classes):
    """Easy uint8 images: class c = a constant colour per channel + noise (GAP-friendly)."""
    rng = np.random.default_rng(seed)
    col = np.random.default_rng(99).integers(20, 236, (6, 3))
    y = np.repeat(np.array(classes), n_per)
    rng.shuffle(y)
    img = col[y][:, :, None] + rng.normal(0, 12, (len(y), 3, 64))
    return np.clip(img, 0, 255).astype(np.uint8).reshape(len(y), -1), y.astype(np.int64)


def _stream(seed=0):
    out = []
    for k, cls in enumerate([[0, 1], [2, 3], [4, 5]]):
        x, y = _data(seed + k, 20, cls)
        out.append([(x[s:s + 10], y[s:s + 10]) for s in range(0, len(x), 10)])
    return out


ARMS = {"finetune": {}, "replay": {"budget": 24}, "derpp": {"budget": 24}, "mir": {"budget": 24, "n_candidates": 8},
        "ewc": {"lam": 10.0, "fisher_samples": 16}, "si": {}, "agem": {"mem_per_task": 6, "ref_batch": 6},
        "lwf": {}, "gdumb": {"budget": 30, "epochs": 2}, "l2init": {"l2init_lam": 1e-3},
        "replay_l2init": {"budget": 24}, "snp": {}, "replay_snp": {"budget": 24},
        "joint": {"joint_epochs": 1, "retrain_every": 2}, "prog": {"col_widths": [8, 8]},
        "prog_replay": {"col_widths": [8, 8], "replay_budget": 20},
        "widen_replay": {"budget": 24, "widen_add": [8, 8]}, "knn": {"encoder": "identity", "budget": 20},
        "clear_sup": {"budget": 24}}
MLP_ARMS = {"cbp": {"replacement_rate": 0.05, "maturity_threshold": 2}, "redo": {"period": 2},
            "replay_cbp": {"budget": 24, "replacement_rate": 0.05, "maturity_threshold": 2},
            "replay_redo": {"budget": 24, "period": 2}, "gpm_grad": {}, "finetune": {}}


def _make(key, seed=1, mlp=False):
    from clr.vision import build
    kw = dict(ARMS[key]) if not mlp else dict(MLP_ARMS[key])
    k = "prog" if key == "prog_replay" else key
    base = dict(BASE, arch="mlp", hidden=[16, 16]) if mlp else BASE
    return build(PS, k, seed=seed, **base, **kw)


def _run(L, stream, tasks):
    for k in tasks:
        for x, y in stream[k]:
            L.observe(x, y)
        L.end_task()


def _roundtrip(L, tmp_path, key, mlp):
    from clr.verify import load_state, save_state
    p = str(tmp_path / f"{key}.npz")
    save_state(L.state_dict(), p)
    L2 = _make(key, mlp=mlp)
    L2.load_state_dict(load_state(p))
    return L2


@pytest.mark.parametrize("key", sorted(ARMS))
def test_bitwise_restart(key, tmp_path):
    torch.set_num_threads(1)
    st = _stream()
    xq, _ = _data(50, 5, [0, 1, 2, 3, 4, 5])
    A = _make(key)
    _run(A, st, [0, 1])
    B = _roundtrip(A, tmp_path, key, False)
    assert np.array_equal(A.predict(xq), B.predict(xq)), "predictions differ after reload"
    _run(A, st, [2])
    _run(B, st, [2])
    assert np.array_equal(A.predict(xq), B.predict(xq)), "continued training differs after reload"


@pytest.mark.parametrize("key", sorted(MLP_ARMS))
def test_bitwise_restart_mlp(key, tmp_path):
    torch.set_num_threads(1)
    st = _stream()
    xq, _ = _data(50, 5, [0, 1, 2, 3, 4, 5])
    A = _make(key, mlp=True)
    _run(A, st, [0, 1])
    B = _roundtrip(A, tmp_path, key, True)
    assert np.array_equal(A.predict(xq), B.predict(xq))
    _run(A, st, [2])
    _run(B, st, [2])
    assert np.array_equal(A.predict(xq), B.predict(xq))


@pytest.mark.parametrize("key", ["replay", "derpp", "gdumb", "replay_l2init", "widen_replay_fixed", "knn"])
def test_byte_constancy(key):
    """Fixed-budget arms: the evaluator-measured state bytes do not grow after the buffers are allocated (scalar
    leaves may lengthen by a few characters only)."""
    from clr.evalx.accounting import measure_state
    from clr.vision import build
    if key == "widen_replay_fixed":
        L = build(PS, "widen_replay", seed=1, **BASE, budget=24, widen_add=[0, 0])
    else:
        L = _make(key)
    st = _stream()
    sizes = []
    for k in range(3):
        for x, y in st[k]:
            L.observe(x, y)
            sizes.append(measure_state(L.state_dict())["array_bytes"])
        L.end_task()
    k0 = len(st[0]) if key == "gdumb" else 0          # GDumb's optimiser state appears at its first retraining
    assert all(s == sizes[k0] for s in sizes[k0:]), sizes


def test_widening_is_function_preserving_and_grows():
    from clr.vision import ConvNet
    g = torch.Generator().manual_seed(0)
    net = ConvNet([3, 8, 8], [8, 16], 6, gen=g)
    x = torch.as_tensor(_data(3, 4, [0, 1, 2])[0])
    before = net(x).detach().clone()
    n0 = sum(p.numel() for p in net.parameters())
    net.widen([16, 32], g)
    after = net(x).detach()
    assert torch.allclose(before, after, atol=1e-5, rtol=1e-5)
    assert sum(p.numel() for p in net.parameters()) > n0


def test_progressive_old_columns_frozen_and_task_agnostic_heads():
    L = _make("prog")
    st = [b * 3 for b in _stream()]              # 3 passes per task (later columns start slower: laterals)
    _run(L, st, [0])
    col0 = {k: v.clone() for k, v in L.net.cols[0].state_dict().items()}
    _run(L, st, [1, 2])
    assert len(L.net.cols) == 3
    for k, v in L.net.cols[0].state_dict().items():
        assert torch.equal(v, col0[k]), k
    assert L.owner.tolist() == [0, 0, 1, 1, 2, 2]
    x, y = _data(7, 20, [0, 1, 2, 3, 4, 5])
    acc_task = []
    out = L.predict(x)
    for k, cls in enumerate([[0, 1], [2, 3], [4, 5]]):
        m = np.isin(y, cls)
        acc_task.append(float((np.array(cls)[out[m][:, cls].argmax(1)] == y[m]).mean()))
    assert min(acc_task) > 0.9          # task-incremental read-out (diagnostic) of the per-column heads


@pytest.mark.parametrize("key", ["finetune", "replay", "ewc", "si", "lwf", "l2init", "derpp", "gdumb"])
def test_one_task_sanity_vs_joint(key):
    """On a single easy task every arm must learn like the joint reference (no protection mechanism may block
    acquisition)."""
    torch.set_num_threads(1)
    from clr.vision import build
    x, y = _data(11, 60, [0, 1, 2])
    xt, yt = _data(12, 30, [0, 1, 2])
    kw = dict(ARMS[key])
    if key == "gdumb":
        kw = {"budget": 200, "epochs": 3}
    accs = {}
    for k, extra in ((key, kw), ("joint", {"joint_epochs": 2})):
        L = build(PS, k, seed=3, **BASE, **extra)
        for s in range(0, len(x), 10):
            L.observe(x[s:s + 10], y[s:s + 10])
        L.end_task()
        accs[k] = float((L.predict(xt).argmax(1) == yt).mean())
    assert accs["joint"] > 0.9
    assert accs[key] >= accs["joint"] - 0.1, accs


# =====================================================================================================================
# RanPAC / NCM (E-B15 heads)
# =====================================================================================================================
def test_ranpac_fixed_lam_is_joint_ridge_and_order_invariant(tmp_path):
    from clr.analytic import RanPACLearner, ridge_joint
    from clr.verify import load_state, save_state
    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 16)).astype(np.float32)
    y = rng.integers(0, 5, 120)
    A = RanPACLearner(16, 5, width=64, lam=3.0, seed=2)
    B = RanPACLearner(16, 5, width=64, lam=3.0, seed=2)
    for s in range(0, 120, 10):
        A.observe(X[s:s + 10], y[s:s + 10])
    perm = rng.permutation(120)
    for s in range(0, 120, 7):
        B.observe(X[perm[s:s + 7]], y[perm[s:s + 7]])
    H = A._h(X)
    Y = np.eye(5)[y]
    W = ridge_joint(H, Y, 3.0)
    assert np.allclose(A.predict(X), H @ W, atol=1e-8)
    assert np.allclose(A.predict(X), B.predict(X), atol=1e-8)
    p = str(tmp_path / "r.npz")
    save_state(A.state_dict(), p)
    C = RanPACLearner(16, 5, width=64, lam=3.0, seed=2)
    C.load_state_dict(load_state(p))
    assert np.array_equal(A.predict(X), C.predict(X))
    D = RanPACLearner(16, 5, width=64, lam=3.0, seed=3)
    with pytest.raises(RuntimeError):
        D.load_state_dict(load_state(p))


def test_ranpac_auto_lam_selects_from_grid_and_ncm():
    from clr.analytic import NCMLearner, RanPACLearner
    rng = np.random.default_rng(1)
    mu = rng.standard_normal((4, 8)) * 3
    y = rng.integers(0, 4, 400)
    X = (mu[y] + rng.standard_normal((400, 8))).astype(np.float32)
    A = RanPACLearner(8, 4, width=128, lam="auto", seed=0)
    N = NCMLearner(8, 4)
    for s in range(0, 400, 20):
        A.observe(X[s:s + 20], y[s:s + 20])
        N.observe(X[s:s + 20], y[s:s + 20])
    A.end_task()
    assert A.lam in A.lam_grid and A.nv > 0 and A.n > A.nv
    assert (A.predict(X).argmax(1) == y).mean() > 0.9
    assert (N.predict(X).argmax(1) == y).mean() > 0.9


# =====================================================================================================================
# uint8 episodes through the evaluator (learner child process)
# =====================================================================================================================
@pytest.mark.skipif(not HAVE_CIFAR, reason="dataset cache absent")
def test_evaluator_runs_uint8_episode_end_to_end():
    from clr.bench import FAMILIES
    from clr.evalx.evaluator import EvalConfig, Evaluator, LearnerSpec
    ep = FAMILIES["E-B13"].make(TINY["E-B13"], 5)
    spec = LearnerSpec("clr.vision:build", {"key": "replay", "x_shape": [3, 32, 32], "widths": [8, 16],
                                            "optimizer": "sgd", "lr": 0.05, "momentum": 0.9, "budget": 10,
                                            "seed": 0})
    cfg = EvalConfig(single_per_cap=2, curve_points=2, fresh_reference=True, persistence=("mid", "final"),
                     eval_every_segments=2)
    rec = Evaluator(ep, spec, cfg, eval_seed=1).run()
    from clr.evalx.metrics import compute
    D = compute(rec)["D"]
    ends = [rec["curves"][str(i)][-1][2] for i in range(len(ep.capabilities))]
    assert abs(D["segment_end_acquisition"] - float(np.mean(ends))) < 1e-12
    assert D["learned_row_lag_segments_max"] == 1        # task 0 is first evaluated after segment 1
    assert not rec["failures"]
    assert rec["canary"]["n"] > 0 and not rec["canary"]["detected"]
    assert all(p["outputs"]["bitwise_all"] for p in rec["persistence"])
    assert all(r["purity"]["digest_unchanged"] for r in rec["rows"])
    assert np.isfinite(rec["R"]["sealed"][-1]).all()
    by = rec["resources"][-1]["evalx_by_key"] if "evalx_by_key" in rec["resources"][-1] else {}
    assert rec["resources"][-1]["evalx_state_bytes"] > 10 * 3072      # 10 uint8 images in the buffer
    assert isinstance(by, dict)


def test_randconv_ridge_exact_restart_and_no_state_change_on_query(tmp_path):
    """F-K-3 baseline: fixed random conv families + exact cumulative ridge = joint ridge on its features; bitwise
    restart; a query before any training leaves the state untouched."""
    from clr.analytic import ridge_joint
    from clr.verify import load_state, save_state, tree_digest
    from clr.vision import build
    kw = dict(x_shape=[3, 8, 8], n_families=2, c=4, pool=2, lam=2.0)
    A = build(PS, "randconv_ridge", seed=3, **kw)
    d0 = tree_digest(A.state_dict())
    A.predict(_data(1, 2, [0, 1])[0])
    assert tree_digest(A.state_dict()) == d0
    st = _stream()
    _run(A, st, [0, 1])
    X = np.concatenate([x for k in (0, 1) for x, _ in st[k]])
    Y = np.concatenate([y for k in (0, 1) for _, y in st[k]])
    H = A._h(X)
    assert np.allclose(A.predict(X), H @ ridge_joint(H, np.eye(6)[Y], 2.0), atol=1e-8)
    p = str(tmp_path / "rc.npz")
    save_state(A.state_dict(), p)
    B = build(PS, "randconv_ridge", seed=3, **kw)
    B.load_state_dict(load_state(p))
    _run(A, st, [2])
    _run(B, st, [2])
    assert np.array_equal(A.predict(X), B.predict(X))
    C = build(PS, "randconv_ridge", seed=4, **kw)
    with pytest.raises(RuntimeError):
        C.load_state_dict(load_state(p))
    D = build(PS, "randconv_ridge", seed=3, **{**kw, "lam": "auto", "lam_per_sample": 1e-3})
    _run(D, st, [0])
    D.predict(X)
    assert abs(D.lam - 1e-3 * D.n) < 1e-12 and D.nv == 0
