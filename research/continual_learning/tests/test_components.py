"""Tests for clr.components (RES-G): Component A (registry + admission), Component B (evidence), solvers,
Component G memories and the E-B7 learners.

Run: PYTHONPATH=src taskset -c 48 python -m pytest -q -p no:cacheprovider tests/test_components.py
"""
import os
import subprocess
import sys

import numpy as np
import pytest

from clr.analytic import ridge_joint
from clr.components import (AdmissionPolicy, AdmissionTransaction, EvidenceConflict, FeatureRegistry, FullArchive,
                            HistoryEnvelope, LinearEvidence, MergeConflict, MigrationRecord, RegistryError,
                            ReservoirArchive, WindowBuffer, affine_family, random_family)
from clr.components.exact_sum import ExactLSStats, canonical_cholesky, canonical_matmul, exact_matmul
from clr.components.solvers import (BlockDiagonal, SolverNotConverged, make_solver, reference_ridge)
from clr.verify import StateCorruptionError

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def _data(n=120, d=6, k=2, seed=0, noise=0.05):
    r = np.random.default_rng(seed)
    Z = r.standard_normal((n, d))
    Y = Z @ r.standard_normal((d, k)) + noise * r.standard_normal((n, k))
    return Z, Y


def _bits(a):
    return np.ascontiguousarray(np.asarray(a, np.float64)).tobytes()


# =====================================================================================================================
# Component B
# =====================================================================================================================
@pytest.mark.parametrize("lam", [1e-3, 1.0])
def test_float64_evidence_equals_weighted_joint_ridge(lam):
    Z, Y = _data()
    w = np.random.default_rng(3).uniform(0.2, 3.0, len(Z))
    ev = LinearEvidence(Z.shape[1], Y.shape[1], lam=lam)
    for i in range(len(Z)):
        ev.observe(Z[i], Y[i], f"e{i}", w[i])
    ev.commit_update()
    Wj = ridge_joint(Z, Y, lam, weights=w)
    assert np.abs(ev.W - Wj).max() < 1e-10


def _exact_ev(**kw):
    return LinearEvidence(6, 2, lam=0.3, accumulation="exact", solver="canonical", predict_mode="exact", **kw)


def test_exact_mode_bitwise_order_and_chunk_invariant():
    Z, Y = _data(n=60)
    ids = [f"e{i}" for i in range(len(Z))]
    states = []
    for seed in range(3):
        p = np.random.default_rng(seed).permutation(len(Z))
        ev = _exact_ev()
        cuts = [0, 7, 30, 31, len(Z)] if seed else [0, len(Z)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            for i in p[a:b]:
                ev.observe(Z[i], Y[i], ids[i])
            ev.commit_update()
        states.append(ev)
    q = np.random.default_rng(9).standard_normal((20, 6))
    for ev in states[1:]:
        assert _bits(ev.S) == _bits(states[0].S) and _bits(ev.B) == _bits(states[0].B)
        assert _bits(ev.W) == _bits(states[0].W)
        assert _bits(ev.predict(q)) == _bits(states[0].predict(q))
        assert ev.state_digest() == states[0].state_digest()
    # float64 reference agrees within tolerance (not bitwise by construction)
    ref = LinearEvidence(6, 2, lam=0.3)
    for i in range(len(Z)):
        ref.observe(Z[i], Y[i], ids[i])
    ref.commit_update()
    assert np.abs(ref.W - states[0].W).max() < 1e-12


def test_exact_predict_batch_invariant_and_matches_blas():
    Z, Y = _data(n=40)
    ev = _exact_ev()
    ev.observe_many(Z, Y, [f"e{i}" for i in range(len(Z))])
    ev.commit_update()
    q = np.random.default_rng(1).standard_normal((25, 6))
    batch = ev.predict(q)
    single = np.vstack([ev.predict(q[i]) for i in range(len(q))])
    assert _bits(batch) == _bits(single)
    assert np.abs(batch - q @ ev.W).max() < 1e-13
    assert _bits(exact_matmul(q, ev.W)) == _bits(batch)
    assert np.abs(canonical_matmul(q, ev.W) - batch).max() < 1e-13


def test_replay_same_id_cannot_double_count():
    Z, Y = _data(n=30)
    for acc in ("float64", "exact"):
        ev = LinearEvidence(6, 2, lam=0.5, accumulation=acc)
        for i in range(30):
            ev.observe(Z[i], Y[i], f"e{i}")
        ev.commit_update()
        dg = ev.state_digest()
        for i in range(30):                        # replay everything (e.g. a resent log)
            assert ev.observe(Z[i], Y[i], f"e{i}") == "duplicate"
        ev.commit_update()
        assert ev.state_digest() == dg
        with pytest.raises(EvidenceConflict):
            ev.observe(Z[0] + 1.0, Y[0], "e0")


def test_retraction_bitwise_in_exact_mode_tolerance_in_float():
    Z, Y = _data(n=50)
    base = _exact_ev()
    base.observe_many(Z[:40], Y[:40], [f"e{i}" for i in range(40)])
    base.commit_update()
    ev = _exact_ev(retain_contributions=True)
    ev.observe_many(Z[:50], Y[:50] * 1e-7, [f"e{i}" for i in range(50)])   # tiny targets: fine grid needed
    ev.commit_update()
    for i in range(40):                     # correct the first 40 to their real targets
        ev.correct(f"e{i}", Z[i], Y[i])
    for i in range(40, 50):
        ev.retract(f"e{i}")
    ev.commit_update()
    assert _bits(ev.S) == _bits(base.S) and _bits(ev.B) == _bits(base.B) and _bits(ev.W) == _bits(base.W)
    assert ev.exact.S.s == base.exact.S.s and all(a == b for a, b in zip(ev.exact.B.k.ravel(),
                                                                           base.exact.B.k.ravel()))
    # float64: algebraically exact, numerically a tolerance
    fb = LinearEvidence(6, 2, lam=0.3)
    fb.observe_many(Z[:40], Y[:40], [f"e{i}" for i in range(40)])
    fb.commit_update()
    fe = LinearEvidence(6, 2, lam=0.3, retain_contributions=True)
    fe.observe_many(Z, Y, [f"e{i}" for i in range(50)])
    fe.commit_update()
    for i in range(40, 50):
        fe.retract(f"e{i}")
    fe.commit_update()
    assert np.abs(fe.W - fb.W).max() < 1e-12


def test_tombstone_and_correction_versions():
    Z, Y = _data(n=5)
    ev = LinearEvidence(6, 2, lam=1.0)
    ev.observe(Z[0], Y[0], "a")
    ev.commit_update()
    with pytest.raises(EvidenceConflict):          # retraction without the contribution must be resupplied
        ev.retract("a")
    ev.retract("a", Z[0], Y[0], 1.0)
    ev.commit_update()
    with pytest.raises(EvidenceConflict):          # tombstone: no silent re-observe
        ev.observe(Z[0], Y[0], "a")
    ev.correct("a", Z[1], Y[1])
    ev.commit_update()
    assert ev.ledger["a"]["version"] == 2 and ev.ledger["a"]["active"]


def test_transaction_rollback_and_proposal_do_not_touch_committed_state():
    Z, Y = _data(n=40)
    ev = LinearEvidence(6, 2, lam=0.5)
    ev.observe_many(Z[:20], Y[:20], [f"e{i}" for i in range(20)])
    ev.commit_update()
    dg, q = ev.state_digest(), Z[20:30]
    p0 = ev.predict(q)
    ev.observe_many(Z[20:], Y[20:], [f"e{i}" for i in range(20, 40)])
    info = ev.propose_update()
    assert info["n_add"] == 20
    assert _bits(ev.predict(q)) == _bits(p0)                    # proposal is not live
    assert not np.array_equal(ev.predict(q, use="proposal"), p0)
    ev.rollback_update()
    assert ev.state_digest() == dg and _bits(ev.predict(q)) == _bits(p0)
    # the rolled-back ids were never recorded: they can be observed again
    assert ev.observe(Z[20], Y[20], "e20") == "staged"


def test_merge_exact_associative_and_dedup():
    Z, Y = _data(n=45)
    ids = [f"e{i}" for i in range(45)]
    whole = _exact_ev()
    whole.observe_many(Z, Y, ids)
    whole.commit_update()
    parts = []
    for a, b in ((0, 15), (15, 30), (30, 45)):
        e = _exact_ev(retain_contributions=True)
        e.observe_many(Z[a:b], Y[a:b], ids[a:b])
        e.commit_update()
        parts.append(e)
    m1 = parts[0].merge(parts[1]).merge(parts[2])
    m2 = parts[0].merge(parts[1].merge(parts[2]))
    for m in (m1, m2):
        assert _bits(m.S) == _bits(whole.S) and _bits(m.W) == _bits(whole.W)
    # overlap: the shared ids are counted once (retained contribution subtracted once)
    ov = _exact_ev(retain_contributions=True)
    ov.observe_many(Z[10:20], Y[10:20], ids[10:20])
    ov.commit_update()
    m3 = parts[0].merge(ov).merge(parts[1]).merge(parts[2])
    assert _bits(m3.S) == _bits(whole.S) and _bits(m3.B) == _bits(whole.B)
    # without retained contributions an overlap is a conflict, never a silent double count
    a, b = _exact_ev(), _exact_ev()
    a.observe(Z[0], Y[0], "x")
    b.observe(Z[0], Y[0], "x")
    a.commit_update()
    b.commit_update()
    with pytest.raises(MergeConflict):
        a.merge(b)


def test_nig_posterior_and_uncertainty():
    Z, Y = _data(n=200, noise=0.1)
    lam = 1e-2
    ev = LinearEvidence(6, 2, lam=lam, a0=1.0, b0=0.01)
    ev.observe_many(Z, Y, [f"e{i}" for i in range(200)])
    ev.commit_update()
    post = ev.posterior()
    A = Z.T @ Z + lam * np.eye(6)
    assert np.abs(post["mean"] - np.linalg.solve(A, Z.T @ Y)).max() < 1e-10
    resid = Y - Z @ post["mean"]
    b_direct = 0.01 + 0.5 * ((resid ** 2).sum(0) + lam * (post["mean"] ** 2).sum(0))
    assert np.allclose(post["b"], b_direct, rtol=1e-8)
    q = Z[:5]
    u = ev.predict_uncertainty(q)
    qq = np.einsum("ij,jk,ik->i", q, np.linalg.inv(A), q)
    assert np.allclose(u["q"], qq, rtol=1e-8)
    assert np.all(u["predictive_var"] > 0)
    # mismatch: a fresh draw from the same mechanism is consistent, a shifted mechanism is flagged
    Zt, Yt = _data(n=200, noise=0.1, seed=0)
    r = np.random.default_rng(5)
    Zf = r.standard_normal((300, 6))
    Wtrue = np.random.default_rng(0).standard_normal((6, 6))  # not used: rebuild the same mechanism below
    ok = ev.mismatch(Zt[:100], Yt[:100])
    bad = ev.mismatch(Zf, Zf @ (post["mean"] + 1.0))
    assert bad["z2_mean"] > 10 * ok["z2_mean"] and bad["ks_p"] < 1e-6
    s = ev.sealing_ready(Z[:10], max_epistemic_std=1.0)
    assert s["ready"]


def test_save_load_persists_W_and_detects_tampering(tmp_path):
    Z, Y = _data(n=30)
    for acc in ("float64", "exact"):
        ev = LinearEvidence(6, 2, lam=0.5, accumulation=acc, retain_contributions=True)
        ev.observe_many(Z, Y, [f"e{i}" for i in range(30)])
        ev.commit_update()
        p = str(tmp_path / f"ev_{acc}.npz")
        ev.save_state(p)
        ev2 = LinearEvidence.load_state(p)
        assert _bits(ev2.W) == _bits(ev.W) and ev2.state_digest() == ev.state_digest()
        assert ev2.observe(Z[0], Y[0], "e0") == "duplicate"           # ledger survives the restart
        assert ev2.verify_weights()["max_abs"] < 1e-12
    raw = bytearray(open(p, "rb").read())
    raw[len(raw) // 2] ^= 0xFF
    open(p, "wb").write(bytes(raw))
    with pytest.raises(StateCorruptionError):
        LinearEvidence.load_state(p)


def test_fresh_process_load_bitwise(tmp_path):
    Z, Y = _data(n=30)
    ev = _exact_ev()
    ev.observe_many(Z, Y, [f"e{i}" for i in range(30)])
    ev.commit_update()
    p = str(tmp_path / "ev.npz")
    ev.save_state(p)
    q = np.random.default_rng(2).standard_normal((8, 6))
    np.save(str(tmp_path / "q.npy"), q)
    code = ("import numpy as np, sys; from clr.components import LinearEvidence; "
            f"ev = LinearEvidence.load_state({p!r}); q = np.load({str(tmp_path / 'q.npy')!r}); "
            "sys.stdout.write(ev.predict(q).tobytes().hex())")
    env = dict(os.environ, PYTHONPATH=SRC, OPENBLAS_NUM_THREADS="2")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True).stdout
    assert out == ev.predict(q).tobytes().hex()


def test_exact_accumulator_canonical_cholesky_matches_lapack():
    Z, Y = _data(n=80)
    st = ExactLSStats(6, 2)
    st.update(Z, Y, np.ones(80))
    S, B, sw, _ = st.floats()
    assert sw == 80.0
    L = canonical_cholesky(S + np.eye(6))
    assert np.abs(L - np.linalg.cholesky(S + np.eye(6))).max() < 1e-12


# =====================================================================================================================
# Component A
# =====================================================================================================================
def _registry_with_history(n=200, seed=0, box=1.0):
    r = np.random.default_rng(seed)
    X = r.uniform(-box, box, (n, 3))
    Y = (X @ np.array([0.5, -1.0, 0.3]) + 0.2)[:, None]
    reg = FeatureRegistry(3)
    reg._append(affine_family(3), {"label": "initial"})
    ev = LinearEvidence(reg.width, 1, lam=1e-3)
    env = HistoryEnvelope(3)
    arch = FullArchive(3, 1)
    for i in range(n):
        ev.observe(reg.features(X[i]), Y[i], f"h{i}")
        env.update(X[i])
        arch.add(X[i], Y[i])
    ev.commit_update()
    return reg, ev, env, arch, X, Y


def _new_regime(n=200, seed=1):
    r = np.random.default_rng(seed)
    X = r.uniform(-2.5, 2.5, (n, 3))
    X[:, 0] = np.sign(X[:, 0]) * r.uniform(1.6, 2.5, n)
    Y = (X @ np.array([0.5, -1.0, 0.3]) + 0.2 + np.sin(3 * X[:, 1]) * (np.abs(X).max(1) > 1.3))[:, None]
    return X, Y


def test_family_identity_persisted_and_tamper_refused(tmp_path):
    f = random_family("rff", 3, 16, 2.0, seed=4)
    reg = FeatureRegistry(3)
    reg._append(affine_family(3), {})
    reg._append(f, {})
    p = str(tmp_path / "reg.npz")
    reg.save(p)
    reg2 = FeatureRegistry.load(p)
    assert reg2.ids() == reg.ids()
    x = np.random.default_rng(0).standard_normal((5, 3))
    assert _bits(reg2.features(x)) == _bits(reg.features(x))
    sd = reg.state_dict()
    sd["families"][1]["params"]["W"] = sd["families"][1]["params"]["W"] + 1e-12
    with pytest.raises(RegistryError):
        FeatureRegistry.from_state_dict(sd)


def test_case1_certified_zero_is_exact_and_equals_backfill():
    reg, ev, env, arch, X, Y = _registry_with_history()
    Xn, Yn = _new_regime()
    gate = {"lo": env.lo, "hi": env.hi, "margin": 0.3}
    cand = random_family("rff", 3, 24, 3.0, seed=7, gate=gate)
    assert np.all(cand(X) == 0.0)                        # the proof obligation, checked on the raw history
    pol = AdmissionPolicy(require_residual=False, min_dev_gain=0.0)
    tx = AdmissionTransaction(reg, ev, envelope=env, policy=pol)
    res = tx.run(cand, (Xn, Yn), old_probes=[("hist", X[:50], Y[:50])])
    assert res.decision == "commit", res.record
    assert res.record["label"] == "exact:case1-certified-zero(envelope)"
    # the zero-filled blocks equal an exact backfill from the archive bitwise (all-zero sums)
    rec_b = AdmissionTransaction(reg, ev, archive=arch, policy=pol)
    reg2, ev2, env2, arch2, _, _ = _registry_with_history()
    rb = AdmissionTransaction(reg2, ev2, archive=arch2, policy=pol).reconstruct(cand, "backfill")
    assert np.all(rb["S_xz"] == 0.0) and np.all(rb["S_zz"] == 0.0) and np.all(rb["B_z"] == 0.0)
    del rec_b
    # old predictions inside the certified region are bitwise unchanged
    p_old = ev.predict(reg2.features(X[:50]))
    p_new = res.evidence.predict(reg.features(X[:50]))
    assert _bits(p_old) == _bits(p_new)


def test_case1_obligation_fails_outside_box_and_no_silent_zero_fill():
    reg, ev, env, arch, X, Y = _registry_with_history()
    Xn, Yn = _new_regime()
    small = {"lo": env.lo * 0.5, "hi": env.hi * 0.5, "margin": 0.3}   # does NOT cover history
    cand = random_family("rff", 3, 24, 3.0, seed=7, gate=small)
    pol = AdmissionPolicy(require_residual=False, min_dev_gain=0.0)
    res = AdmissionTransaction(reg, ev, envelope=env, policy=pol).run(cand, (Xn, Yn))
    assert res.decision == "reject" and "cannot reconstruct" in res.record["reason"]
    assert res.record["unchanged"]
    dense = random_family("rff", 3, 24, 3.0, seed=8)
    res2 = AdmissionTransaction(reg, ev, envelope=env, policy=pol).run(dense, (Xn, Yn))
    assert res2.decision == "reject" and res2.record["unchanged"]
    pol_unsafe = AdmissionPolicy(require_residual=False, min_dev_gain=0.0, allow_uncertified_zero_fill=True)
    res3 = AdmissionTransaction(reg, ev, envelope=env, policy=pol_unsafe).run(dense, (Xn, Yn))
    assert res3.decision == "commit" and res3.record["label"] == "approximate:zero-filled-UNCERTIFIED"
    assert "approximate:zero-filled-UNCERTIFIED" in res3.evidence.taints


def test_case2_exact_backfill_equals_joint_ridge_and_reservoir_is_labelled():
    reg, ev, env, arch, X, Y = _registry_with_history()
    Xn, Yn = _new_regime()
    cand = random_family("rff", 3, 24, 3.0, seed=7)
    pol = AdmissionPolicy(require_residual=False, min_dev_gain=0.0)
    res = AdmissionTransaction(reg, ev, archive=arch, policy=pol).run(cand, (Xn, Yn))
    assert res.decision == "commit" and res.record["label"] == "exact:case2-backfill"
    Zall = reg.features(X)                               # registry now includes cand
    assert np.abs(res.evidence.W - ridge_joint(Zall, Y, 1e-3)).max() < 1e-8
    # approximate reservoir backfill: labelled, measured, tainted
    reg2, ev2, _, _, X2, Y2 = _registry_with_history()
    resv = ReservoirArchive(3, 1, capacity=40, seed=0)
    resv.add(X2, Y2)
    res2 = AdmissionTransaction(reg2, ev2, archive=resv, policy=pol).run(cand, (Xn, Yn))
    if res2.decision == "commit":
        assert res2.record["label"].startswith("approximate:reservoir")
        assert res2.evidence.taints
    st4 = res2.record["steps"]["4_reconstruct"]
    assert st4.get("label", "").startswith("approximate:reservoir") or "error" in st4


def test_window_case1_plus_backfill_equals_full_backfill():
    reg, ev, env, arch, X, Y = _registry_with_history(n=150)
    Xn, Yn = _new_regime(n=60)
    win = WindowBuffer(3, 1, capacity=80)
    win.add(X, Y)
    # 60 new-regime rows arrive BEFORE the admission (they are inside the window)
    for i in range(60):
        ev.observe(reg.features(Xn[i]), Yn[i], f"n{i}")
        arch.add(Xn[i], Yn[i])
    ev.commit_update()
    win.add(Xn, Yn)
    gate = {"lo": win.evicted.lo, "hi": win.evicted.hi, "margin": 0.3}
    cand = random_family("rff", 3, 24, 3.0, seed=7, gate=gate)
    pol = AdmissionPolicy(require_residual=False, min_dev_gain=-1.0, on_old_regression="reject",
                          old_tol_rel=10.0, old_tol_abs=10.0)
    rw = AdmissionTransaction(reg, ev, window=win, policy=pol).reconstruct(cand, "case1_window")
    rf = AdmissionTransaction(reg, ev, archive=arch, policy=pol).reconstruct(cand, "backfill")
    assert rw["label"] == "exact:case1-certified-zero+window-backfill"
    for k in ("S_xz", "S_zz", "B_z"):
        assert np.abs(rw[k] - rf[k]).max() < 1e-10


def test_reject_and_isolate_leave_state_untouched():
    reg, ev, env, arch, X, Y = _registry_with_history()
    Xn, Yn = _new_regime()
    pol = AdmissionPolicy(require_residual=False, min_dev_gain=0.99)
    cand = random_family("rff", 3, 8, 3.0, seed=7)
    res = AdmissionTransaction(reg, ev, archive=arch, policy=pol).run(cand, (Xn, Yn))
    assert res.decision == "reject" and res.record["unchanged"] and res.evidence is ev
    # isolate: an old-capability gate that the candidate cannot meet (requires a 99% MSE reduction on old probes)
    pol2 = AdmissionPolicy(require_residual=False, min_dev_gain=-10.0, old_tol_rel=-0.99, old_tol_abs=0.0)
    res2 = AdmissionTransaction(reg, ev, archive=arch, policy=pol2).run(
        cand, (Xn, Yn), old_probes=[("hist", X[100:], Y[100:])])
    assert res2.decision == "isolate"
    assert res2.record["unchanged"] and len(reg.families) == 1 and res2.evidence is ev
    pol3 = dict(pol2.__dict__, on_old_regression="reject")
    res3 = AdmissionTransaction(reg, ev, archive=arch, policy=AdmissionPolicy(**pol3)).run(
        cand, (Xn, Yn), old_probes=[("hist", X[100:], Y[100:])])
    assert res3.decision == "reject" and res3.record["unchanged"]


def test_tombstone_blocks_readmission_and_pruning_is_exact():
    reg, ev, env, arch, X, Y = _registry_with_history()
    cand = random_family("rff", 3, 8, 3.0, seed=7)
    pol = AdmissionPolicy(require_residual=False, min_dev_gain=-10.0)
    Xn, Yn = _new_regime()
    res = AdmissionTransaction(reg, ev, archive=arch, policy=pol).run(cand, (Xn, Yn))
    assert res.decision == "commit"
    ev2 = res.evidence
    mig = MigrationRecord([cand.family_id], [], "test prune", "exact:subblock-prune", {"note": "unit test"}, "test")
    off = reg.retire(cand.family_id, mig)
    keep = np.arange(off)
    ev3 = ev2.pruned(keep)
    assert _bits(ev3.S) == _bits(ev2.S[:off, :off])
    assert np.abs(ev3.W - ev.W).max() < 1e-10            # pruned back to the old features: old solution
    with pytest.raises(RegistryError):
        reg.check_admissible(cand)
    res2 = AdmissionTransaction(reg, ev3, archive=arch, policy=pol).run(cand, (Xn, Yn))
    assert res2.decision == "reject" and "tombstoned" in res2.record["reason"]


# =====================================================================================================================
# Solvers
# =====================================================================================================================
def test_exact_solvers_match_reference_and_labels():
    r = np.random.default_rng(0)
    Z = r.standard_normal((600, 12)) * np.geomspace(1, 1e-2, 12)
    Y = Z @ r.standard_normal((12, 2))
    Wr, info = reference_ridge(Z, Y, 1e-2)
    assert info["ld_rel_residual"] < 1e-15
    for spec in ({"kind": "cholesky"}, {"kind": "incremental_qr"}, {"kind": "sqrt_rls_potter"},
                 {"kind": "woodbury", "innovation": True}, {"kind": "woodbury", "innovation": False},
                 {"kind": "sparse_direct"}, {"kind": "pcg", "rtol": 1e-12}):
        s = make_solver(spec, 12, 2, 1e-2)
        for a in range(0, 600, 50):
            s.update(Z[a:a + 50], Y[a:a + 50])
        W = s.solve()
        assert s.label in ("exact", "exact-to-tol")
        assert np.linalg.norm(W - Wr) / np.linalg.norm(Wr) < 1e-7, s.name


def test_pcg_raises_instead_of_returning_silently():
    r = np.random.default_rng(1)
    Z = r.standard_normal((200, 20)) * np.geomspace(1, 1e-4, 20)
    s = make_solver({"kind": "pcg", "rtol": 1e-14, "maxiter": 3}, 20, 1, 1e-8)
    s.update(Z, Z[:, :1])
    with pytest.raises(SolverNotConverged):
        s.solve()


def test_block_diagonal_exact_iff_cross_covariance_zero():
    r = np.random.default_rng(2)
    Z = np.zeros((100, 8))
    Z[:50, :4] = r.standard_normal((50, 4))
    Z[50:, 4:] = r.standard_normal((50, 4))
    Y = r.standard_normal((100, 1))
    s = BlockDiagonal(8, 1, 0.1, block=4)
    s.update(Z, Y)
    assert s.omitted()["exact"] and np.abs(s.solve() - ridge_joint(Z, Y, 0.1)).max() < 1e-12
    s2 = BlockDiagonal(8, 1, 0.1, block=4)
    s2.update(r.standard_normal((100, 8)), Y)
    assert not s2.omitted()["exact"] and s2.omitted()["omitted_rel_fro"] > 0


# =====================================================================================================================
# E-B7 learners
# =====================================================================================================================
@pytest.mark.parametrize("variant", ["certzero", "residual_gated", "backfill", "approx"])
def test_expansion_learner_persistence_and_labels(tmp_path, variant):
    from clr.bench import make
    from clr.components.learners import ExpansionLearner
    from clr.verify import load_state, save_state
    ep = make("E-B7", {"n_phase1": 4, "n_phase2": 3, "n_train": 96}, 7)
    L = ExpansionLearner(ep.in_dim, 1, variant=variant, seed=7, check_every=96, window=192,
                         old_tol_rel=1e9 if variant == "approx" else 0.25)
    half = len(ep.train_events) // 2
    for e in ep.train_events[:half]:
        L.observe(e["x"], e["y"])
    p = str(tmp_path / "L.npz")
    save_state(L.state_dict(), p)
    L2 = ExpansionLearner(ep.in_dim, 1, variant=variant, seed=7)
    L2.load_state_dict(load_state(p))
    for e in ep.train_events[half:]:
        L.observe(e["x"], e["y"])
        L2.observe(e["x"], e["y"])
    q = ep.capabilities[-1].splits["dev_anchor"][0]
    assert _bits(L.predict(q)) == _bits(L2.predict(q))
    labels = [a["label"] for a in L.resources()["admissions"]]
    expect = {"certzero": "exact:case1", "residual_gated": "isolated-module", "backfill": "exact:case2",
              "approx": "approximate:reservoir"}[variant]
    assert labels and all(lb.startswith(expect) for lb in labels)
    if variant == "approx" and labels:
        assert L.ev.taints


# =====================================================================================================================
# Component G memories
# =====================================================================================================================
@pytest.mark.parametrize("memory", ["routed", "hashmap", "knn", "rfridge"])
@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_memories_persist_from_empty_and_respect_budget(tmp_path, memory, kind):
    from clr.components.sparse_memory import build_memory
    from clr.verify import load_state, save_state
    r = np.random.default_rng(0)
    out = 5 if kind == "classification" else 2
    spec = {"in_dim": 8, "out_dim": out, "kind": kind}
    L = build_memory(spec, seed=3, memory=memory, budget_bytes=32768)
    save_state(L.state_dict(), str(tmp_path / "empty.npz"))            # empty state must serialise
    L0 = build_memory(spec, seed=3, memory=memory, budget_bytes=32768)
    L0.load_state_dict(load_state(str(tmp_path / "empty.npz")))
    X = r.standard_normal((300, 8))
    Y = r.integers(0, out, 300) if kind == "classification" else r.standard_normal((300, out))
    for a in range(0, 300, 25):
        L.observe(X[a:a + 25], Y[a:a + 25])
        L0.observe(X[a:a + 25], Y[a:a + 25])
    p = str(tmp_path / "m.npz")
    save_state(L.state_dict(), p)
    L2 = build_memory(spec, seed=3, memory=memory, budget_bytes=32768)
    L2.load_state_dict(load_state(p))
    q = r.standard_normal((40, 8))
    assert _bits(L2.predict(q)) == _bits(L.predict(q)) == _bits(L0.predict(q))
    assert L.resources()["persistent_bytes"] <= 32768
    single = np.vstack([L.predict(q[i:i + 1]) for i in range(len(q))])
    if memory == "routed":     # routing (cell choice) is canonical => bitwise batch invariant; readout is BLAS
        assert np.array_equal(np.concatenate([L.route(q[i:i + 1]) for i in range(len(q))]), L.route(q))
        assert np.abs(single - L.predict(q)).max() <= 1e-12 * max(1.0, np.abs(single).max())
    if memory == "hashmap":    # signatures canonical and values stored verbatim => bitwise
        assert _bits(single) == _bits(L.predict(q))
